import json, os, sys
from pathlib import Path
suite, run = map(Path, sys.argv[1:3])
mode, lin, conc, rate, count = sys.argv[3:]
lin, conc, count = map(int, (lin, conc, count))
model = "/mnt/share/weight/Qwen4-35B-A3B-W4A8C8-20261214"
prompt_file = Path("${OPT_ROOT}/b8_baseline") / f"prompt-{lin}.json"
prompt = json.loads(prompt_file.read_text())
data = run / "data"
data.mkdir()
(data / "train.jsonl").symlink_to("/home/datasets/gsm8k/train.jsonl")
line = json.dumps(dict(question=prompt, answer="#### 0"), ensure_ascii=False) + "\n"
with (data / "test.jsonl").open("w") as f:
    for i in range(count):
        f.write(line)
source = Path("${USER_HOME}/perf_res/pure_d_128k_1k_c100_pr22201_20261119_205423/run.py").read_text().split("\nr='/home/")[0]
if mode == "P":
    source = source.replace("StablePerfMetricCalculator", "DefaultPerfMetricCalculator")
args = dict(
    model="Qwen4-35B-A3B-W4A8C8-PLE-MXFP8",
    path=model,
    host_ip="${VLLM_HOST_IP:-127.0.0.1}",
    host_port=21310,
    batch_size=conc,
    request_rate=float(rate),
    max_out_len=1024 if mode == "D" else 1,
    retry=1,
    generation_kwargs=dict(temperature=0, ignore_eos=True),
)
(run / "run.py").write_text(
    source + "\nmodels[0].update(" + repr(args) + ")\ndatasets=gsm8k_datasets\ndatasets[0][\"path\"]=" + repr(str(data)) + "\n"
)
