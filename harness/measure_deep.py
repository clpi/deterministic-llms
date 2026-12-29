"""Run the cold comparators and deep search independently on the same frozen rows."""
import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch
import measure_pretrained_adaptation as prior

ROOT = prior.ROOT
PIN = json.loads((ROOT / "out/pretrained-adaptation/RESULTS.json").read_text())
CONTRACT = prior.CONTRACT


def load(path, key):
    ref = PIN["models"][key]
    revision = CONTRACT["models"][key]
    if json.loads((path / "identity.json").read_text()) != dict(model=key, revision=revision):
        raise ValueError("wrong checkpoint")
    files = {p.name: prior.sha(p) for p in path.iterdir() if p.is_file() and p.name != "identity.json"}
    if files != dict(ref["file_sha256"], **{"model.safetensors": ref["weight_sha256"]}):
        raise ValueError(f"changed model or tokenizer files at {path}")
    model = prior.AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, torch_dtype=torch.float32, attn_implementation="eager"
    ).eval().requires_grad_(False)
    tokenizer = prior.AutoTokenizer.from_pretrained(path, local_files_only=True)
    return model, tokenizer, f'{key}@{revision}:{ref["weight_sha256"]}'


def run(model_dir, dataset, phase, output):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    if prior.sha(dataset) != PIN["dataset_sha256"]:
        raise ValueError("changed dataset")
    texts = pq.read_table(dataset, columns=["text"]).column("text").to_pylist()
    eligible = [i for i, t in enumerate(texts) if 900 <= len(t) < 1300]
    indices = [eligible[(2*i+1)*len(eligible)//32] for i in range(16)]
    assert len(set(indices)) == 16 and not set(indices).intersection(PIN["selected_rows"])
    output.mkdir(exist_ok=True, parents=True)
    for key in CONTRACT["models"]:
        short = key.split("/")[-1]
        model, tokenizer, identity = load(model_dir/short, key)
        records = []
        record = dict(model=identity, dataset=PIN["dataset_sha256"], phase=phase,
                      torch=torch.__version__, transformers=prior.transformers_version, rows=records)
        realizers = {m: prior.PretrainedAtlas(model, prior.atlas_for(model, m), identity)
                     for m in CONTRACT["comparators"] if m not in ("unigram_cache","lora_last_projection","soft_prompt")}
        for idx in indices:
            ids = tokenizer(texts[idx], add_special_tokens=False, truncation=True,
                            max_length=128, return_tensors="pt").input_ids
            if ids.shape != (1,128):
                raise ValueError("short row")
            methods = {}
            row = dict(row=idx, tokens=ids[0].tolist(), methods=methods)
            if phase == "reference":
                for m in CONTRACT["comparators"]:
                    result = prior.measure_method(model, ids, m, realizers, 40, 64)
                    methods[m] = {k: v for k, v in result.items()
                                  if k not in ("attempts","admitted_before","admitted_after")}
            elif phase == "response":
                from deep_response import response
                response(realizers["frozen"], ids, row)
            else:
                from deep_experiment import experiment
                experiment(realizers["frozen"], ids, row, audit=not records)
            records.append(row)
            print(key, phase, idx, len(records), flush=True)
            (output/f"{short}-{phase}.json").write_text(json.dumps(record, separators=(",",":"))+"\n")
        del realizers, model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--phase", choices=("reference","deep","response"), required=True)
    parser.add_argument("--output", type=Path, default=ROOT/"out/deep")
    run(**vars(parser.parse_args()))
