import os, json, hashlib, re, time, sys, fcntl
from pathlib import Path
from jevstudy.schema import read_jsonl
from jevstudy.adapters.qwen_local import choice_prompt, parse_final_choice


def main():
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from importlib.metadata import version

    name, shard, parts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    tp = len(os.environ["CUDA_VISIBLE_DEVICES"].split(","))
    size, rev = (
        ("8", "b968826d9c46dd6066d109eabc6255188de91218")
        if name == "q8"
        else ("32", "9216db5781bf21249d130ec9da846c4624c16137")
    )
    root = Path("runs/large") / name
    root.mkdir(parents=True, exist_ok=True)
    lock = open(root / f"worker{shard}.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    source = Path("data/large/items.jsonl")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert digest == "d5c73e2a4be4ee83fb333415b04d8838e0a375b0e22674974b1ea4a1d050f620"
    items = read_jsonl(source)
    fixed = {
        r["item_id"]: r
        for r in read_jsonl("runs/" + name + "-full/predictions.jsonl")
        if r["condition_id"] == "canonical_order"
    }
    ids = [i for i in range(shard, len(items), parts)]
    path = (
        Path(os.environ["HF_HOME"])
        / "hub"
        / f"models--Qwen--Qwen3-{size}B"
        / "snapshots"
        / rev
    )
    assert path.is_dir()
    cfg = dict(
        model=name,
        revision=rev,
        engine=version("vllm"),
        torch=version("torch"),
        transformers=version("transformers"),
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        max_tokens=4096,
        input_sha256=digest,
        shards=parts,
        tensor_parallel_size=tp,
        seed=4901,
    )
    meta = root / f"worker{shard}.json"
    if meta.exists():
        assert json.loads(meta.read_text()) == cfg
    else:
        meta.write_text(json.dumps(cfg, indent=2))
    llm = LLM(
        model=str(path),
        tensor_parallel_size=tp,
        max_model_len=8192,
        dtype="bfloat16",
        gpu_memory_utilization=float(os.environ["LIMIT"]),
        max_num_seqs=64,
        max_num_batched_tokens=4096,
        disable_custom_all_reduce=True,
        enable_prefix_caching=True,
        seed=4901,
        enforce_eager=True,
        generation_config="vllm",
    )
    engine = llm.llm_engine
    tok = llm.get_tokenizer()
    prompts = {}
    for i in ids:
        x = items[i]
        assert fixed[x["item_id"]]["model_revision"] == rev
        q = choice_prompt(x, "Reason briefly and finish with FINAL: <option letter>.")
        p = tok.apply_chat_template(
            [{"role": "user", "content": q}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        assert len(p) <= 4096
        prompts[i] = p

    def jobs():
        for block in range(4):
            for i in ids:
                for j in range(block * 5, block * 5 + 5):
                    target = root / f"{i:04}-{j:02}.json"
                    if target.exists():
                        continue
                    seed = (
                        int(
                            hashlib.sha256(
                                f"4901:{items[i]['item_id']}".encode()
                            ).hexdigest()[:8],
                            16,
                        )
                        + j
                    )
                    yield i, j, seed, target

    todo = jobs()
    pending = {}
    done = 0
    start = time.monotonic()
    print(
        "scheduled",
        len(ids) * 20,
        "max prompt",
        max(map(len, prompts.values())),
        flush=True,
    )
    while True:
        while len(pending) < 96:
            job = next(todo, None)
            if job is None:
                break
            i, j, seed, target = job
            rid = f"{i}-{j}"
            sp = SamplingParams(
                temperature=0.6,
                top_p=0.95,
                top_k=20,
                max_tokens=4096,
                seed=seed,
                skip_special_tokens=False,
                output_kind=RequestOutputKind.FINAL_ONLY,
            )
            engine.add_request(rid, {"prompt_token_ids": prompts[i]}, sp)
            pending[rid] = (i, j, seed, target, time.monotonic())
        if not pending:
            break
        for output in engine.step():
            if not output.finished:
                continue
            i, j, seed, target, t0 = pending.pop(output.request_id)
            x = items[i]
            o = output.outputs[0]
            assert o.finish_reason in ("length", "stop")
            text = o.text
            plain = re.sub(
                r"(\bFINAL\s*:\s*)\*\*([A-Z])\*\*", r"\1\2", text, flags=re.I
            )
            k = parse_final_choice(text, x["option_order"])
            result = dict(
                item_id=x["item_id"],
                condition_id=x["condition_id"],
                index=j,
                seed=seed,
                model=name,
                revision=rev,
                fixed=fixed[x["item_id"]]["answer_key"],
                input_tokens=len(prompts[i]),
                tokens=len(o.token_ids),
                finish=o.finish_reason,
                raw=text,
                strict=k,
                normalized=k or parse_final_choice(plain, x["option_order"]),
                queue_inclusive_s=time.monotonic() - t0,
            )
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, ensure_ascii=False))
            tmp.replace(target)
            done += 1
            if done <= 3 or done % 100 == 0:
                print(
                    "completed",
                    done,
                    "seconds",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    print("finished", name, shard, done, flush=True)


if __name__ == "__main__":
    main()
