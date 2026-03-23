import math
from typing import List, Tuple

import kenlm
import torch
import torchaudio
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
import heapq
from collections import defaultdict

#ENABLE_CUDA = True
ENABLE_CUDA = False

# ---------------------------------------------------------------------------
# Provided utility — do NOT modify
# ---------------------------------------------------------------------------

def _log_add(a: float, b: float) -> float:
    """Numerically stable log(exp(a) + exp(b))."""
    if a == float('-inf'):
        return b
    if b == float('-inf'):
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


class Wav2Vec2Decoder:
    def __init__(
            self,
            model_name="facebook/wav2vec2-base-100h",
            lm_model_path="lm/3-gram.pruned.1e-7.arpa.gz",
            beam_width=3,
            alpha=1.0,
            beta=1.0,
            temperature=1.0,
        ):
        """
        Args:
            model_name (str): Pretrained Wav2Vec2 model from HuggingFace.
            lm_model_path (str): Path to a KenLM .arpa/.arpa.gz model.
                Pass None to disable LM (Tasks 1–3).
            beam_width (int): Number of hypotheses kept during beam search.
            alpha (float): LM weight used in shallow fusion and rescoring.
                score = log_p_acoustic + alpha * log_p_lm + beta * num_words
            beta (float): Word insertion bonus (see above).
            temperature (float): Scales acoustic logits before softmax.
                T < 1 sharpens the distribution (model more confident).
                T > 1 flattens it (model less confident, giving LM more
                influence). T = 1.0 leaves logits unchanged.
        """
        # Interact with processor/model ONLY here and in decode() to obtain
        # logits — no further model calls are allowed anywhere else.
        self.processor = Wav2Vec2Processor.from_pretrained(model_name)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_name)

        # Addon to run the model on GPU
        self.device = torch.device("cuda" if ENABLE_CUDA and torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available():
            print("CUDA is available")
            #self.processor.to(device)
            self.model.to(self.device)

        self.vocab = {i: c for c, i in self.processor.tokenizer.get_vocab().items()}
        self.blank_token_id = self.processor.tokenizer.pad_token_id
        self.word_delimiter = self.processor.tokenizer.word_delimiter_token
        self.beam_width = beam_width
        self.alpha = alpha
        self.beta = beta
        self.log10_coef = math.log10(math.e)  # to take into account that kenlm model gives scores in log10
        self.temperature = temperature
        self.lm_model = kenlm.Model(lm_model_path) if lm_model_path else None

    # -----------------------------------------------------------------------
    # Provided utility — do NOT modify
    # -----------------------------------------------------------------------

    def _ids_to_text(self, token_ids: List[int]) -> str:
        """Convert a list of token IDs to a decoded string."""
        text = ''.join(self.vocab[i] for i in token_ids)
        return text.replace(self.word_delimiter, ' ').strip().lower()

    # -----------------------------------------------------------------------
    # Tasks 1–4: implement the methods below
    # -----------------------------------------------------------------------
    def _merge_ids(self, token_ids: List[int]) -> List[int]:
        merged_ids = [token_ids[i - 1] for i in range(1, len(token_ids))
                      if token_ids[i - 1] != token_ids[i] and token_ids[i - 1] != self.blank_token_id]
        if token_ids[-1] != self.blank_token_id:
            merged_ids.append(token_ids[-1])
        return merged_ids

    def greedy_decode(self, logits: torch.Tensor) -> str:
        """
        Perform greedy decoding (find the best CTC path).

        Args:
            logits (torch.Tensor): Logits from Wav2Vec2 model (T, V).

        Returns:
            str: Decoded transcript.
        """
        # for greedy decode there is no need to use softmax in general, but we need it for temperature experiments
        log_probs = torch.log_softmax(logits, dim=-1)
        merged_ids = self._merge_ids(log_probs.argmax(dim=1).tolist())
        return self._ids_to_text(merged_ids)

    def beam_search_decode(self, logits: torch.Tensor, return_beams: bool = False, with_lm_fusion: bool = False):
        """
        Perform beam search decoding (no LM).

        Args:
            logits (torch.Tensor): Logits from Wav2Vec2 model (T, V), where
                T - number of time steps and
                V - vocabulary size.
            return_beams (bool): Return all beam hypotheses for second-pass
                LM rescoring.
            with_lm_fusion (bool): enable LM fusion

        Returns:
            Union[str, List[Tuple[List[int], float]]]:
                str - best decoded transcript (if return_beams=False).
                List[Tuple[List[int], float]] - list of (token_ids, log_prob)
                    tuples sorted best-first (if return_beams=True).
        """
        # this implementation is heavily influenced by the reference from https://gist.github.com/awni/56369a90d03953e370f3964c826ed4b0
        # my train of thoughts was similar, but I miserably failed on calculating probabilities in log space and
        # handling of same edge cases
        id_to_char = lambda id: self.vocab[id].lower() if self.vocab[id] != self.word_delimiter else ' '

        # sequence, prob ending on char - 0, prob ending on eps - 1. In logspace 0 prob = -inf, 1 prob = 0
        beams = [("#", float('-inf'), 0)] # '#' char is used as sentinel
        log_probs = torch.log_softmax(logits, dim=-1)

        # go over time
        for t in range(log_probs.shape[0]):
            # candidates dictionary for the next step.
            # Key - proposed sequence, value (prob ending on char, prob ending on eps). In logspace 0 prob = -inf
            next = defaultdict(lambda: (float('-inf'), float('-inf')))

            # expand every beam
            for seq, cur_prob_char, cur_prob_eps in beams:
                # go over vocab
                for id in range(log_probs.shape[1]):
                    log_prob = log_probs[t][id].item()
                    #print("log_prob", log_prob)

                    if self.blank_token_id == id:
                        # proposal ends with blank
                        prob_char, prob_eps = next[seq]
                        # calculate probability to end with eps, eps either repeated or added after a char
                        # (sum of couples of multiplied probs)
                        new_prob_eps = _log_add(cur_prob_char + log_prob, cur_prob_eps + log_prob)
                        # accumulate probability to end with eps
                        new_prob_eps = _log_add(new_prob_eps, prob_eps)
                        # store new probs
                        next[seq] = (prob_char, new_prob_eps)
                     #   print("case1", (prob_char, new_prob_eps))
                    elif id_to_char(id) == seq[-1]:
                        # proposal ends with the same char
                        # case 1: char - eps - char. The sequence gets new character
                        new_seq = seq + id_to_char(id)
                        prob_char, prob_eps = next[new_seq]
                        # add prob for the new branch char-eps-char
                        new_prob_char = _log_add(prob_char, cur_prob_eps + log_prob)
                        next[new_seq] = (new_prob_char, prob_eps)
                      #  print("case2", (new_prob_char, prob_eps), new_seq, (prob_char, prob_eps), (cur_prob_char, cur_prob_eps))

                        # case 2: char is repeated, The sequence is not extended
                        prob_char, prob_eps = next[seq]
                        new_prob_char = _log_add(prob_char, cur_prob_char + log_prob)
                        next[seq] = (new_prob_char, prob_eps)
                      #  print("case3", (new_prob_char, prob_eps))
                    else:
                        # proposal is a new char
                        new_seq = seq + id_to_char(id)
                        prob_char, prob_eps = next[new_seq]
                        # the new prob to end with a new char is accumulated from two sources
                        # 1) prev was ended with char
                        new_prob_char = _log_add(prob_char, cur_prob_char + log_prob)
                        # 2) prev was ended with eps
                        new_prob_char = _log_add(new_prob_char, cur_prob_eps + log_prob)
                        next[new_seq] = (new_prob_char, prob_eps)
                      #  print("case4", (new_prob_char, prob_eps))

            # sort candidates by sum probability of ending on char and eps in reverse order to get top k later
            # print(next)
            # if t == 1:
            #     raise Exception()
            if with_lm_fusion:
                # AM score (combined with eps and without eps at the end) + alpha * log(LM score) + betta * len(seq)
                comparator = lambda x: _log_add(x[1][0], x[1][1]) + \
                                       self.alpha * self.lm_model.score(x[0][1:], bos=True, eos=False) / self.log10_coef + \
                                       + self.beta * (len(x[0]) - 1)
            else:
                comparator = lambda x: _log_add(x[1][0], x[1][1])

            candidates = sorted(list(next.items()), key=comparator, reverse=True)
            beams = [(item[0], item[1][0], item[1][1]) for item in candidates[:self.beam_width]]

        if return_beams:
            return beams

        # return only the best beam
        return beams[0][0].strip()[1:]

    def beam_search_with_lm(self, logits: torch.Tensor) -> str:
        """
        Perform beam search decoding with shallow LM fusion.

        Args:
            logits (torch.Tensor): Logits from Wav2Vec2 model (T, V), where
                T - number of time steps and
                V - vocabulary size.

        Returns:
            str: Decoded transcript.
        """
        if not self.lm_model:
            raise ValueError("KenLM model required for LM shallow fusion")
        return self.beam_search_decode(logits, return_beams=False, with_lm_fusion=True)

    def lm_rescore(self, beams: List[Tuple[List[int], float]]) -> str:
        """
        Perform second-pass LM rescoring on beam search outputs.

        Args:
            beams (List[Tuple[List[int], float]]): List of (token_ids, log_prob)
                tuples from beam_search_decode(logits, return_beams=True).

        Returns:
            str: Best rescored transcript.
        """
        if not self.lm_model:
            raise ValueError("KenLM model required for LM rescoring")

        comparator = lambda x: self.alpha * _log_add(x[1], x[2]) + \
                               self.beta * self.lm_model.score(x[0][1:], bos=True, eos=False) / self.log10_coef

        candidates = sorted(beams, key=comparator, reverse=True)
        return candidates[0][0].strip()[1:]

    # -----------------------------------------------------------------------
    # Provided — do NOT modify
    # -----------------------------------------------------------------------
    def encode(self, audio_input: torch.Tensor) -> torch.Tensor:
        inputs = self.processor(audio_input, return_tensors="pt", sampling_rate=16000)
        with torch.no_grad():
            # addon to run on GPU
            inputs.to(self.device)
            return self.model(inputs.input_values.squeeze(0)).logits[0]

    def decode(self, audio_input: torch.Tensor, method: str = "greedy") -> str:
        """
        Run the full decoding pipeline on a raw audio tensor.

        Args:
            audio_input (torch.Tensor): 1-D or 2-D audio waveform at 16 kHz.
            method (str): One of "greedy", "beam", "beam_lm", "beam_lm_rescore".

        Returns:
            str: Decoded transcript (lowercase).
        """
        inputs = self.processor(audio_input, return_tensors="pt", sampling_rate=16000)
        with torch.no_grad():
            # addon to run on GPU
            inputs.to(self.device)
            logits = self.model(inputs.input_values.squeeze(0)).logits[0]

        # Temperature scaling (Task 3): flatten/sharpen the distribution
        # before log_softmax.  T=1.0 is a no-op.  Your decoders must call
        # torch.log_softmax on the logits they receive — do not call it here.
        logits = logits / self.temperature

        if method == "greedy":
            return self.greedy_decode(logits)
        elif method == "beam":
            return self.beam_search_decode(logits)
        elif method == "beam_lm":
            return self.beam_search_with_lm(logits)
        elif method == "beam_lm_rescore":
            beams = self.beam_search_decode(logits, return_beams=True)
            return self.lm_rescore(beams)
        else:
            raise ValueError(
                f"Unknown method '{method}'. "
                "Choose one of: 'greedy', 'beam', 'beam_lm', 'beam_lm_rescore'."
            )


# ---------------------------------------------------------------------------
# Quick debug helper — run this file directly to sanity-check your decoder
# on the provided examples/ clips before evaluating on the full test sets.
# ---------------------------------------------------------------------------

def test(decoder: Wav2Vec2Decoder, audio_path: str, reference: str) -> None:
    import jiwer

    audio_input, sr = torchaudio.load(audio_path)
    assert sr == 16000, f"Expected 16 kHz, got {sr} Hz for {audio_path}"

    print("=" * 60)
    print(f"REF : {reference}")

    for method in [ "beam", "beam_lm", "beam_lm_rescore"]: #, "greedy"]:
        try:
            hyp = decoder.decode(audio_input, method=method)
        except NotImplementedError:
            print(f"  [{method}] not yet implemented")
            continue
        except ValueError as e:
            print(f"  [{method}] skipped ({e})")
            continue
        cer = jiwer.cer(reference, hyp)
        wer = jiwer.wer(reference, hyp)
        print(f"  [{method}] {hyp}")
        print(f"           WER={wer:.2%}  CER={cer:.2%}")


if __name__ == "__main__":
    # Reference transcripts are lowercase to match the evaluation manifests.
    # examples/ clips are for quick debugging only — use data/librispeech_test_other/
    # and data/earnings22_test/ for all reported metrics.
    test_samples = [
        ("examples/sample1.wav", "if you are generous here is a fitting opportunity for the exercise of your magnanimity if you are proud here am i your rival ready to acknowledge myself your debtor for an act of the most noble forbearance"),
        ("examples/sample2.wav", "and if any of the other cops had private rackets of their own izzy was undoubtedly the man to find it out and use the information with a beat such as that even going halves and with all the graft to the upper brackets he'd still be able to make his pile in a matter of months"),
        ("examples/sample3.wav", "guess a man gets used to anything hell maybe i can hire some bums to sit around and whoop it up when the ships come in and bill this as a real old martian den of sin"),
        ("examples/sample4.wav", "it was a tune they had all heard hundreds of times so there was no difficulty in turning out a passable imitation of it to the improvised strains of i didn't want to do it the prisoner strode forth to freedom"),
        ("examples/sample5.wav", "marguerite tired out with this long confession threw herself back on the sofa and to stifle a slight cough put up her handkerchief to her lips and from that to her eyes"),
        ("examples/sample6.wav", "at this time all participants are in a listen only mode"),
        ("examples/sample7.wav", "the increase was mainly attributable to the net increase in the average size of our fleets"),
        ("examples/sample8.wav", "operating surplus is a non cap financial measure which is defined as fully in our press release"),
    ]

    decoder = Wav2Vec2Decoder()  # set lm_model_path for Tasks 4+

    for audio_path, reference in test_samples:
        test(decoder, audio_path, reference)
