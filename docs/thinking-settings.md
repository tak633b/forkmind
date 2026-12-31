# 思考の設定の渡し方と、効いているかの確かめ

合議の解く役は、70〜90秒で答えを返さないと捨てられる。思考の設定が効いていないと、思考だけで時間を使い切り、答えが1本も残らない。渡し方はモデルとエンジンごとに違うので、長い測定の前に1問で確かめる。

## 1問で確かめる

```bash
# 思考を切ったつもりのモデル
python cli.py doctor --think-url http://127.0.0.1:18943/v1 --think-expect off
# 短くしたつもりのモデル（既定は 2,000 字まで。--think-max-chars で変える）
python cli.py doctor --think-url http://127.0.0.1:18953/v1 --think-expect short
# 要求に足す項目を試す
python cli.py doctor --think-url http://127.0.0.1:18953/v1 --think-expect off \
  --think-extra-body '{"chat_template_kwargs": {"enable_thinking": false}}'
```

BigCodeBench-Hard と同じくらいの長さの問題を1問流し、思考の字数、答えの字数、終わり方、秒数を出す。次のどれかに当たると `NG` と出て、終了コードが1になる。

- 70秒（`--think-limit-sec`）以内に答え終わらない
- 答えが空
- `off` を選んだのに、思考の出力がある
- `short` を選んだのに、思考が上限の字数を超えた

思考をサーバーが隠して返さない時は、字数が0に見える。その場合も、時間切れと空の答えでは気付ける。

## モデルとエンジンごとの渡し方

2026-12-31、M5 16GB で効いた物。「起動の引数」は、モデルのサーバーを立てる時に付ける。

| モデル | エンジン | 起動の引数 | 備考 |
|---|---|---|---|
| SmolSwarm-9B | llama.cpp | `--reasoning-budget 0` | 切れる |
| gemma-4-12B | llama.cpp | `--reasoning-budget 0` | 切れる |
| Dory2.0-4B | llama.cpp（対応版） | `--reasoning off` | 切れる |
| Majorana-1 | llama.cpp（対応版） | `--reasoning-effort none --reasoning-budget 256` | `--reasoning-effort none` だけでは止まらない。上限を付けても、2,000字を超える事がある |
| Muse Glimmer 1.5 | llama.cpp | `--reasoning-effort low` | 短くなる。切る選択肢は無い |
| gemma-4-E4B | mlx-lm | `--chat-template-args '{"enable_thinking":false}'` | 切れる |

起動の引数を付けず、要求に足す項目だけで効くかも、`doctor` の1問で測った（2026-12-31、M5 16GB、2本同時の設定で1本だけ流した。1回ずつ）。

| モデル（llama.cpp） | 要求で渡した物 | 思考 | 答え | 秒 | 結果 |
|---|---|---|---|---|---|
| Dory2.0-4B | `reasoning_effort: none`（forkmind の既定） | 6,166 字 | 0 字 | 52.8 | 効かない |
| Dory2.0-4B | 上に `chat_template_kwargs: {"enable_thinking": false}` を足す | 0 字 | 2,302 字 | 19.5 | 効いた |
| Muse Glimmer 1.5 | `reasoning_effort: none`（forkmind の既定） | 5,206 字 | 0 字 | 70.0（打ち切り） | 効かない |
| Muse Glimmer 1.5 | `reasoning_effort: low` | 1,732 字 | 1,552 字 | 40.9 | 効いた |
| Muse Glimmer 1.5 | `none` に `chat_template_kwargs: {"reasoning_effort": "low"}` を足す | 5,278 字 | 0 字 | 70.0（打ち切り） | 効かない |

- Muse Glimmer は、解く役の `reasoning_effort` を `low` にすれば、起動の引数が無くても短くなる。`peers[].reasoning_effort` に書く。
- 起動の引数を付けた SmolSwarm-9B（`--reasoning-budget 0`）と Dory2.0-4B（`--reasoning off`）は、同じ1問で思考が0字だった。
- ほかのモデルが要求の項目だけで効くかは、測っていない。

## forkmind が送る項目と、足し方

forkmind が要求に付けるのは `reasoning_effort`（解く役は `none`、審判は `low`。`auto` は `high` になる）と、`high` の時の `thinking_token_budget`。これを読まないエンジンには、項目を足せる。

| 相手 | サーバーの引数 | 要求ごとの項目 |
|---|---|---|
| `--peer-url` | `--peer-extra-body JSON` | `peers[].extra_body` |
| `--swarm-url` | `--swarm-extra-body JSON` | `peers[].extra_body` |
| `--council-judge-url` | `--council-judge-extra-body JSON` | `judge_extra_body` |

- 何も書かなければ、送る物は前と同じ。
- サーバーの引数は、`preset` で選ばれた解く役にも引き継がれる。`peers` を自分で並べた時は、書いた物だけを使う。
- `judge_url` を要求で指定した時は、`judge_extra_body` だけを使う。サーバーの引数は、`judge_url` を指定しない時に効く。
- `model`、`messages`、`stream` は上書きできない。

## 答えを捨てた理由

合議の返事の `forkmind_meta` に、使わなかった答えの理由が残る。

```json
"dropped": [{"role": "peer:swarm_0", "reason": "timeout", "sec": 70.0}],
"judge_failure": {"judge": "custom:neutrino-2", "reason": "timeout", "sec": 60.0}
```

| 理由 | 意味 |
|---|---|
| `timeout` | 時間切れ。思考が長い時は、まずこれになる |
| `thinking_only` | 思考だけで終わり、答えが無い |
| `empty` | 思考も答えも空 |
| `http_500` など | サーバーがエラーを返した。数字は HTTP の番号 |
| `connection_error` | つながらない、途中で切れた |
| `bad_response` | 返事の形が違う |

`dropped` は、捨てた物が無い時も空の一覧で入る。検証に落ちた答えを直す段（`blackboard_rounds` が2以上の時）で返事が無かった相手も、`r2_` などを付けた名前で入る。`judge_failure` は、審判が答えなかった時だけ入り、その時は本体のモデルが代わりに選ぶ。`/health` の `council_stats` には、起動してからの数（`council_dropped_answers`、`council_judge_failures`）が出る。
