from wav2vec2decoder import Wav2Vec2Decoder
import torchaudio
import sys, csv, os
import jiwer
import time
import json
import torch

def encode_dataset(dset_name):
    decoder = Wav2Vec2Decoder(lm_model_path=None)

    with open(os.path.join("data", dset_name, "manifest.csv")) as fd:
        reader = csv.DictReader(fd)
        for row in reader:
            fname = row['path']

            audio_input, sr = torchaudio.load(fname)
            assert sr == 16000, f"Expected 16 kHz, got {sr} Hz for {fname}"

            logits = decoder.encode(audio_input)
            torch.save(logits, fname.replace(".wav", ".pt"))


def run_evaluation(decoder, method, on_logits=False, dataset="librispeech_test_other", temperature=1.0):
    references, predictions = [], []

    with open(os.path.join("data", dataset, "manifest.csv")) as fd:
        reader = csv.DictReader(fd)
        for row in reader:
            fname, reference = row['path'], row['text']
            references.append(reference)

            if on_logits:
                logits = torch.load(fname.replace(".wav", ".pt"))
                logits = logits / temperature
                if method == "greedy":
                    hyp = decoder.greedy_decode(logits)
                elif method == "beam":
                    hyp = decoder.beam_search_decode(logits)
                elif method == "beam_lm":
                    hyp = decoder.beam_search_with_lm(logits)
                elif method == "beam_lm_rescore":
                    beams = decoder.beam_search_decode(logits, return_beams=True)
                    hyp = decoder.lm_rescore(beams)
            else:
                audio_input, sr = torchaudio.load(fname)
                assert sr == 16000, f"Expected 16 kHz, got {sr} Hz for {fname}"

                hyp = decoder.decode(audio_input, method=method)
            predictions.append(hyp)

    print(len(references), len(predictions))
    cer = jiwer.cer(references, predictions)
    wer = jiwer.wer(references, predictions)
    print(f"  method [{method}] last prediction: {hyp}")
    print(f"           WER={wer:.2%}  CER={cer:.2%}")
    return {"cer": cer, "wer": wer}


def evaluate_task1():
    print("Task 1 evaluation:")
    decoder = Wav2Vec2Decoder(lm_model_path=None)
    res = run_evaluation(decoder, "greedy", on_logits=True)
    return [res]


def evaluate_task2():
    print("Task 2 evaluation:")
    results = []

    for beam_width in [1, 3, 10, 50]:
        print("Beam width:", beam_width)
        decoder = Wav2Vec2Decoder(lm_model_path=None, beam_width=beam_width)
        start = time.perf_counter()
        res = run_evaluation(decoder, "beam")
        stop = time.perf_counter()
        res["beam_width"] = beam_width
        res["execution_time"] = stop - start
        results.append(res)
        print(f"Execution time: {res['execution_time']:.6f} seconds")

    return results

def evaluate_task3():
    print("Task 3 evaluation:")
    results = []
    for temp in [0.5, 0.8, 1.0, 1.2, 1.5, 2.0]:
        print("Temperature:", temp)
        decoder = Wav2Vec2Decoder(lm_model_path=None, temperature=temp)
        res = run_evaluation(decoder, "greedy", on_logits=True)
        res["temperature"] = temp
        results.append(res)

    return results

def evaluate_task4():
    alphas = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0]
    betas = [0.0, 0.5, 1.0, 1.5]
    results = []

    for alpha in alphas:
        for beta in betas:
            decoder = Wav2Vec2Decoder(lm_model_path="lm/3-gram.pruned.1e-7.arpa.gz", alpha=alpha, beta=beta, beam_width=10)
            res = run_evaluation(decoder, "beam_lm", on_logits=True)
            res['alpha'] = alpha
            res['beta'] = beta
            res['beam_width'] = 10
            results.append(res)

    return results

def evaluate_task5():
    print("Task 5 evaluation:")
    BEST_ALPHA = 0.05
    BEST_DELTA = 0

    decoder = Wav2Vec2Decoder(lm_model_path="lm/4-gram.arpa.gz", alpha=BEST_ALPHA, beta=BEST_DELTA, beam_width=10)
    res = run_evaluation(decoder, "beam_lm_rescore", on_logits=True)
    res['alpha'] = BEST_ALPHA
    res['beta'] = BEST_DELTA
    res['beam_width'] = 10
    return [res]

def evaluate_task6():
    print("Task 6 evaluation:")
    alphas = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0]
    betas = [0.0, 0.5, 1.0, 1.5]
    results = []

    for alpha in alphas:
        for beta in betas:
            decoder = Wav2Vec2Decoder(lm_model_path="lm/3-gram.pruned.1e-7.arpa.gz", alpha=alpha, beta=beta, beam_width=10)
            res = run_evaluation(decoder, "beam_lm_rescore", on_logits=True)
            res['alpha'] = alpha
            res['beta'] = beta
            res['beam_width'] = 10
            results.append(res)

    return results

def evaluate_task7():
    print("Task 7 evaluation:")
    BEST_ALPHA = 0.05
    BEST_BETA = 0
    BEST_BEAM_WIDTH = 10
    BEST_LM_MODEL = "lm/3-gram.pruned.1e-7.arpa.gz"

    results = []
    decoder = Wav2Vec2Decoder(lm_model_path=BEST_LM_MODEL, alpha=BEST_ALPHA, beta=BEST_BETA, beam_width=BEST_BEAM_WIDTH)
    for method in ['greedy', 'beam', 'beam_lm', 'beam_lm_rescore']:
        beta = 0 if method == "beam_lm_rescore" else BEST_BETA
        decoder.beta = beta

        for dataset in ["librispeech_test_other", "earnings22_test"]:
            res = run_evaluation(decoder, method, on_logits=True, dataset=dataset)
            res["method"] = method
            res['alpha'] = BEST_ALPHA
            res['beta'] = beta
            res['beam_width'] = BEST_BEAM_WIDTH
            res['dataset'] = dataset
            res['lm_model'] = BEST_LM_MODEL
            results.append(res)

    decoder.beta = BEST_BETA
    dataset = "earnings22_test"
    for temp in [0.5, 1.0, 1.5, 2.0]:
        for method in ['greedy', 'beam_lm']:
            res = run_evaluation(decoder, method, on_logits=True, dataset=dataset, temperature=temp)
            res['alpha'] = BEST_ALPHA
            res['beta'] = BEST_BETA
            res['temp'] = temp
            res['beam_width'] = BEST_BEAM_WIDTH
            results.append(res)

    return results

def evaluate_task8():
    pass

def evaluate_task9():
    print("Task 9 evaluation:")
    BEST_ALPHA = 0.05
    BEST_BETA = 0
    BEST_BEAM_WIDTH = 10
    BEST_LM_METHOD = 'beam_lm'
    LM_MODEL = "lm/financial-3gram.arpa.gz"
    decoder = Wav2Vec2Decoder(lm_model_path=LM_MODEL, alpha=BEST_ALPHA, beta=BEST_BETA, beam_width=BEST_BEAM_WIDTH)
    results = []

    for dataset in ['librispeech_test_other', 'earnings22_test']:
        res =  run_evaluation(decoder, BEST_LM_METHOD, on_logits=True, dataset=dataset)
        res['alpha'] = BEST_ALPHA
        res['beta'] = BEST_BETA
        res['beam_width'] = BEST_BEAM_WIDTH
        res['method'] = BEST_LM_METHOD
        res['lm_model'] = LM_MODEL
        res['dataset'] = dataset
        results.append(res)

    return results

def evaluate_lm_fix():
    print("Find where LM fixes the response")
    LM_MODEL = "lm/3-gram.pruned.1e-7.arpa.gz"
    DATASET = 'librispeech_test_other'
    BEAM_WIDTH = 3
    decoder_shallow = Wav2Vec2Decoder(lm_model_path=LM_MODEL, alpha=0.5, beta=0, beam_width=BEAM_WIDTH)
    decoder_rescore = Wav2Vec2Decoder(lm_model_path=LM_MODEL, alpha=1, beta=0.5, beam_width=BEAM_WIDTH)

    with open(os.path.join("data", DATASET, "manifest.csv")) as fd:
        reader = csv.DictReader(fd)
        for row in reader:
            fname, reference = row['path'], row['text']

            logits = torch.load(fname.replace(".wav", ".pt"))
            hyp_beam = decoder_shallow.beam_search_decode(logits)
            cer_beam = jiwer.cer(reference, hyp_beam)
            wer_beam = jiwer.wer(reference, hyp_beam)

            hyp_shallow = decoder_shallow.beam_search_with_lm(logits)
            cer_shallow = jiwer.cer(reference, hyp_shallow)
            wer_shallow = jiwer.wer(reference, hyp_shallow)

            if cer_shallow < cer_beam or wer_shallow < wer_beam:
                print("refe:", reference)
                print("beam cer", cer_beam, "wer", wer_beam)
                print("beam:", hyp_beam)
                print("shallow cer", cer_shallow, "wer", wer_shallow)
                print("shal:", hyp_shallow)

            beams = decoder_rescore.beam_search_decode(logits, return_beams=True)
            hyp_rescore = decoder_rescore.lm_rescore(beams)
            cer_rescore = jiwer.cer(reference, hyp_rescore)
            wer_rescore = jiwer.wer(reference, hyp_rescore)
            if cer_rescore < cer_beam or wer_rescore < wer_beam:
                print("refe:", reference)
                print("beam cer", cer_beam, "wer", wer_beam)
                print("beam:", hyp_beam)
                print("shallow cer", cer_rescore, "wer", wer_rescore)
                print("shal:", hyp_rescore)




if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:", sys.argv[0], "task_number")
        sys.exit(-1)

    if sys.argv[1] == 'encode':
        if len(sys.argv) < 3:
            print("Usage:", sys.argv[0], "encode dataset_name")
            sys.exit(-1)

        dataset_name = sys.argv[2]
        print("Encoding", dataset_name)
        encode_dataset(dataset_name)
        print("Done")

        sys.exit(0)

    task_num = int(sys.argv[1])

    tasks = [evaluate_task1, evaluate_task2, evaluate_task3, evaluate_task4, evaluate_task5, evaluate_task6,
             evaluate_task7, evaluate_task8, evaluate_task9, evaluate_lm_fix]

    if task_num > len(tasks):
        print("Unknown task to evaluate:", task_num)
        sys.exit(-1)

    results = tasks[task_num-1]()
    print("Results:\n", json.dumps(results, indent=2))
