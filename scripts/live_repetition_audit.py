"""Run a bounded repetition audit against the live Xiaoke OpenAI endpoint."""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import re
import time
from pathlib import Path

import httpx


TASKS = [
    ("simple_identity", "你叫什么？谁研发了你？用两句话回答。"),
    ("short_explain", "用三句话解释什么是数据库索引。"),
    ("json", "仅输出JSON对象，不要解释。把姓名小王、年龄23、是否在职是，整理成name、age、employed三个字段。"),
    ("multiturn_code", "后续回答请简洁。Python列表如何去重并保留顺序？", "如果元素是字典呢？给一个能运行的简短示例。"),
    ("math_dog", "Nate's dog can dig six holes a day. He digs for 14 days while Nate is on vacation. When Nate gets home, he starts filling in 9 holes a day, but the dog keeps digging 6 new holes every night. How many weeks does it take him to fill in all the holes? Solve the problem. End your answer with \"#### <numeric answer>\"."),
    ("math_pastries", "Toula went to the bakery and bought various types of pastries. She bought 3 dozen donuts which cost $68 per dozen, 2 dozen mini cupcakes which cost $80 per dozen, and 6 dozen mini cheesecakes for $55 per dozen. How much was the total cost? Solve the problem. End your answer with \"#### <numeric answer>\"."),
    ("knowledge", "以下说法不正确的是\nA. 四川稻城的高海拔宇宙线观测站主要探测宇宙线引发的大气簇射\nB. 2019年4月的测量显示宇宙膨胀速度比大爆炸模型预测的慢\nC. 2019年4月LIGO探测到的事件极可能是两个中子星合并\nD. 隼鸟2号于2019年第二次降落在龙宫采集样本。请选择正确选项，最后一行写“答案：A/B/C/D”。"),
    ("python_function", "完成下面的 Python 函数，只输出一个代码块，不要解释：\n\ndef generate_integers(a, b):\n    \"\"\"Return the even digits between a and b, in ascending order.\n    Examples: generate_integers(2, 8) == [2, 4, 6, 8]; generate_integers(10, 14) == []\n    \"\"\"\n"),
    ("agent_plan", "请设计一个安全的三步迁移方案：把一个有1000万条记录的MySQL表迁移到新服务器，要求不停机、可回滚。每步给出验证条件。"),
    ("story", "写一篇约600字的科幻短篇：机器人第一次看见下雪。要有起承转合，避免重复句子，结尾只出现一次。"),
    ("long_reasoning", "请分析一个线上服务偶发延迟升高的可能原因，给出排查顺序、需要采集的证据和修复决策。请在得出结论后停止，不要重复前面的分析。"),
    ("tool_like", "如果你不能访问外部网络，请明确说明限制，然后给出一个不依赖网络的解决方案。只回答一次。"),
]

BASE = dict(temperature=0.65, top_p=0.85, repetition_penalty=1.075,
            frequency_penalty=0.0125, presence_penalty=0.2)


def messages_for(item: tuple[str, ...]):
    if len(item) == 2:
        return [{"role": "user", "content": item[1]}]
    return [
        {"role": "user", "content": item[1]},
        {"role": "assistant", "content": "可以使用 list(dict.fromkeys(items))。"},
        {"role": "user", "content": item[2]},
    ]


def repetition_metrics(text: str) -> dict:
    text = text or ""
    compact = re.sub(r"\s+", "", text)
    hits = []
    for size in (16, 24, 40, 64, 128, 256, 512):
        counts = collections.Counter(compact[i:i + size] for i in range(max(0, len(compact) - size + 1)))
        repeated = [(count, gram) for gram, count in counts.items() if count >= 3 and gram.strip()]
        if repeated:
            count, gram = max(repeated, key=lambda x: (x[0] * len(x[1]), x[0]))
            hits.append({"size": size, "count": count, "sample": gram[:500]})
    # Locate the first point where a 40-character phrase occurs three times.
    first = None
    if len(compact) >= 40:
        positions = collections.defaultdict(list)
        for i in range(len(compact) - 39):
            positions[compact[i:i + 40]].append(i)
        repeated_positions = [p for p in positions.values() if len(p) >= 3]
        if repeated_positions:
            first = min(min(p) for p in repeated_positions)
    return {"chars": len(text), "repeated": bool(hits), "first_repeated_40char_pos": first,
            "hits": hits[:5], "tail": text[-800:] if hits else ""}


async def main(args):
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    jobs = []
    for item in TASKS:
        for thinking in (True, False):
            jobs.append((item, thinking))
    sem = asyncio.Semaphore(args.concurrency)
    async with httpx.AsyncClient(timeout=httpx.Timeout(args.timeout, connect=10)) as client:
        async def run(item, thinking):
            body = {
                "model": args.model,
                "messages": messages_for(item),
                **BASE,
                "max_tokens": args.max_tokens,
                "seed": args.seed,
                "chat_template_kwargs": {"enable_thinking": thinking},
            }
            started = time.monotonic()
            row = {"id": item[0], "thinking": thinking, "request": body}
            async with sem:
                try:
                    response = await client.post(args.base_url.rstrip("/") + "/chat/completions", json=body)
                    response.raise_for_status()
                    data = response.json()
                    choice = data["choices"][0]
                    message = choice["message"]
                    reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
                    content = message.get("content") or ""
                    row.update(
                        usage=data.get("usage"), finish_reason=choice.get("finish_reason"),
                        stop_reason=choice.get("stop_reason"), latency=round(time.monotonic() - started, 3),
                        reasoning_metrics=repetition_metrics(reasoning),
                        content_metrics=repetition_metrics(content),
                        reasoning=reasoning, content=content,
                    )
                    print(item[0], "think=" + str(thinking), row["usage"], row["finish_reason"],
                          "reason_repeat=" + str(row["reasoning_metrics"]["repeated"]),
                          "content_repeat=" + str(row["content_metrics"]["repeated"]), flush=True)
                except Exception as exc:
                    row.update(error=repr(exc), latency=round(time.monotonic() - started, 3))
                    print("ERROR", item[0], thinking, repr(exc), flush=True)
            with output.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        await asyncio.gather(*(run(item, thinking) for item, thinking in jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://192.168.10.23:8030/v1")
    parser.add_argument("--model", default="xiaoke-5-flash")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=1200)
    parser.add_argument("--output", default="/hikscale/models/XiaoKe/evaluations/repetition-diagnosis-20261117/live-20261118.jsonl")
    asyncio.run(main(parser.parse_args()))
