"""Generate 50 spoken exchanges plus the next user turn from synthetic dialogue."""

import argparse
import audioop
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import wave

RATE = 16_000
SAMPLE_COUNTS = {
    "user": (16961, 6720, 16481, 9920, 12000, 11360, 13920),
    "assistant": (89600, 106241, 5942, 149120, 71681, 44801, 112007),
}
TOPICS = (
    "星星", "小溪", "松树", "萤火虫", "河边", "脚印", "露珠", "木桥", "树林", "小路",
    "山坡", "石头", "树洞", "苔藓", "小兔子", "小鹿", "松鼠", "刺猬", "飞鸟", "蝴蝶",
    "雏菊", "花瓣", "山风", "雨滴", "远山", "月光", "雾气", "脚步", "果子", "草地",
    "晚霞", "小船", "树梢", "湖面", "钟声", "路灯", "星光", "小屋", "风铃", "河滩",
    "云朵", "石桥", "树影", "木门", "篱笆", "鸟鸣", "溪水", "蒲公英", "鹅卵石", "归路",
)
MACOS_VOICES = {"user": "Eddy (中文（中国大陆）)", "assistant": "Tingting"}
ESPEAK_VOICES = {"user": "cmn+m3", "assistant": "cmn+f3"}


def narration(role, topic, samples):
    seconds = samples / RATE
    if role == "user":
        if seconds < 0.52:
            return "嗯。"
        if seconds < 0.8:
            return f"{topic}呢？"
        return f"后来看到{topic}了吗？"
    if seconds < 0.55:
        return "是呀。"
    if seconds < 3.5:
        return f"它看到了{topic}，决定停下来观察一会儿。"
    if seconds < 6.3:
        return (
            f"小鹿沿着林间的小路走过去，远远看到了{topic}，"
            "它打算记住这个地方，下次带朋友也来看看。"
        )
    return (
        f"小鹿沿着静静的小路一直走，终于看到了{topic}。"
        "它本来想立刻赶回家，后来停了一下，"
        f"认真听了听四周的动静，把{topic}记在自己的小本子里。"
        "这样等它回到家，就能给朋友讲今天看到的事情了。"
    )


def synthesize(engine, scratch, index, role, line):
    raw = scratch / f"{index:03d}.wav"
    if engine == "say":
        command = [
            engine, "-v", MACOS_VOICES[role], "-r", "185",
            "--data-format=LEI16@16000", "-o", str(raw), line,
        ]
    else:
        command = [engine, "-v", ESPEAK_VOICES[role], "-s", "185", "-w", str(raw), line]
    subprocess.run(command, check=True)
    with wave.open(str(raw), "rb") as source:
        if (source.getnchannels(), source.getsampwidth()) != (1, 2):
            raise ValueError(f"Expected mono PCM16 from {engine}: {raw.name}")
        return source.readframes(source.getnframes())


def write_clip(root, scratch, engine, item):
    index, role, line, samples = item
    pcm = synthesize(engine, scratch, index, role, line)
    block = 320
    rms = [audioop.rms(pcm[i:i + block], 2) for i in range(0, len(pcm), block)]
    threshold = max(16, max(rms, default=0) * 0.025)
    voiced = [i for i, value in enumerate(rms) if value >= threshold]
    if not voiced:
        raise ValueError(f"Synthesis produced no speech for clip {index}")
    left, right = max(0, voiced[0] - 1) * block, (voiced[-1] + 3) * block
    pcm = pcm[left:right]
    fitted, _ = audioop.ratecv(pcm, 2, 1, len(pcm) // 2, samples, None)
    fitted = fitted[:samples * 2].ljust(samples * 2, b"\0")
    # Distinguish audio cache keys even when short clips use the same words.
    fitted = audioop.mul(fitted, 2, 0.86 + index / 1000)
    file = Path("audio") / f"{index:03d}-{role}.wav"
    with wave.open(str(root / file), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(RATE)
        writer.writeframes(fitted)
    return {"index": index, "role": role, "file": file.as_posix(), "samples": samples}


def generate(root, engine):
    engine = engine or next((name for name in ("say", "espeak-ng") if shutil.which(name)), None)
    if not engine or not shutil.which(engine):
        raise SystemExit("Install espeak-ng or use macOS say with the Mandarin voices.")
    (root / "audio").mkdir(parents=True, exist_ok=True)
    items = []
    for turn, topic in enumerate(TOPICS):
        for role, counts in SAMPLE_COUNTS.items():
            samples = counts[turn % len(counts)]
            items.append((len(items) + 1, role, narration(role, topic, samples), samples))
    items.append((101, "user", "然后它回家了吗？", SAMPLE_COUNTS["user"][-1]))
    with TemporaryDirectory() as temp, ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(write_clip, root, Path(temp), engine, item) for item in items]
        clips = [future.result() for future in futures]
    case = {
        "request": {
            "runtime_prompt_language": "zh-CN",
            "runtime_workload_class": "committed_reply",
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "images": [],
        },
        "history_audio": clips[:-1],
        "history_text": [{"role": role, "content": line} for _, role, line, _ in items[:-1]],
        "current_audio": clips[-1],
        "last_user_control": {"type": "text", "text": "听完本轮音频后，接着之前的故事回答。"},
        "system_message": {"role": "system", "content": "请用中文延续对话和原来的故事。"},
    }
    (root / "case50.json").write_text(json.dumps(case, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Generated {len(clips)} audio clips ({sum(c['samples'] for c in clips) / RATE:.3f} s).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture_dir", type=Path)
    parser.add_argument("--tts", choices=("say", "espeak-ng"))
    args = parser.parse_args()
    generate(args.fixture_dir, args.tts)
