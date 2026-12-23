"""Run a short LoRA VQA pilot."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from spatial_vqa.model import SatelliteVLM, cached_features


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("data/model"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--out", type=Path, default=Path("evidence"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(29)
    rng = random.Random(29)
    records = [json.loads(line) for line in (args.prepared / "questions.jsonl").read_text().splitlines()]
    family = defaultdict(list)
    for row in records:
        family[row["split"], row["family"]].append(row)
    names = ("presence", "comparison", "count", "scene")
    train = [row for name in names for row in rng.sample(family["train",name],6)]
    holdout = [row for name in names for row in rng.sample(family["test",name],6)]
    image_ids = {row["image_id"] for row in train + holdout}
    engine = SatelliteVLM(args.model, threads=2)
    paths = {key: args.prepared / "images" / f"{key}.png" for key in image_ids}
    lookup, features = cached_features(engine,paths,args.out.parent/"feature-cache")

    def scores(rows, image_ids=None):
        images = image_ids if image_ids is not None else [r["image_id"] for r in rows]
        tokens = [engine.encode(r["question"],r["options"]) for r in rows]
        return engine.logits(tokens,[len(r["options"]) for r in rows],features[[lookup[i] for i in images]])

    @torch.no_grad()
    def evaluate(rows, images=None):
        result=[]
        for offset in range(0,len(rows),8):
            batch=rows[offset:offset+8]
            keys=None if images is None else images[offset:offset+8]
            result.extend(r["options"][i] for r,i in zip(batch,scores(batch,keys).argmax(1).tolist(),strict=True))
        return result

    before = evaluate(holdout)
    engine.apply_lora(rank=4,last_layers=4)
    optimizer=torch.optim.AdamW([p for p in engine.model.parameters() if p.requires_grad],lr=0.001)
    rng.shuffle(train)
    losses=[]
    for start in range(0,len(train),6):
        batch=train[start:start+6]
        optimizer.zero_grad()
        labels=torch.tensor([r["options"].index(r["answer"]) for r in batch])
        loss=F.cross_entropy(scores(batch),labels)
        loss.backward()
        optimizer.step()
        losses.append(round(loss.item(),5))
        print(f"LoRA step {len(losses)}/4",flush=True)
    engine.save_adapter(args.out/"pilot-adapter.safetensors",4,4)
    after=evaluate(holdout)
    test_keys=sorted({r["image_id"] for r in holdout})
    shuffle=dict(zip(test_keys,test_keys[1:]+test_keys[:1],strict=True))
    control=evaluate(holdout,[shuffle[r["image_id"]] for r in holdout])
    def correct(predictions):
        return sum(a==r["answer"] for r,a in zip(holdout,predictions,strict=True))
    evidence={"test_questions":len(holdout),"test_images":len(test_keys),"train_questions":len(train),
              "steps":len(losses),"losses":losses,
              "base_correct":correct(before),"tuned_correct":correct(after),
              "tuned_shuffled_correct":correct(control),
              "results":[{**r,"base":b,"tuned":a,"shuffled":c}
                         for r,b,a,c in zip(holdout,before,after,control,strict=True)]}
    save(args.out/"vqa.json",evidence)
    print({k:v for k,v in evidence.items() if k!="results"},flush=True)


if __name__=="__main__":
    main()
