# BigCodeBench-Hard の「緩めた採点」

公式の試験には、問題文に書かれていない条件で落ちる物がある。この repo で使う20問では12問。その条件だけを外した採点を、参考の列として出せるようにした。

- 点と呼ぶのは、公式の試験の結果だけ。緩めた採点は、README の表や、ほかで公表された点とは比べられない。
- 既定では、公式の点だけが出る。緩めた採点は `--relaxed` を付けた時だけ、別の列（`relaxed`、`bcb_relaxed_hits`）に出る。
- 公式の試験の文は変えない。`benchmarks/bcb_relaxed.py` が、写しの一部を書き換えて使う。書き換える所が見つからない時は、エラーで止まる。
- 公式で合格した答えは、緩めた採点でも合格にする。
- 残りの8問（13、19、123、129、273、274、308、313）は緩めない。緩めた採点の列にも、公式の結果がそのまま入る。

## 使い方

```bash
# 保存してある答え（1行に {"task": "BigCodeBench/15", "text": "..."}）を採点する
python benchmarks/grade_answers.py answers.jsonl
python benchmarks/grade_answers.py answers.jsonl --relaxed

# ベンチを流しながら、参考の列も出す
python benchmarks/bench_arc_bcb_council_vs_cloud.py --mode local --out out.json --relaxed
```

ほかのベンチには `--relaxed` を付けていない。どれも公式の点だけを出す。

## 問題ごとの緩め方

| 問題 | 問題文に無い条件 | 緩めた後の見方 |
|---|---|---|
| 15 | エラー文に `Error executing command` という言葉を入れる | 出力に終了コードの `1` があればよい |
| 17 | `Popen` に、名前を文字列のまま渡す | `Popen` が1回呼ばれていればよい。渡し方は見ない |
| 120 | 乱数を引く順番。件数は、終わりの日を数えない日数 | 日付の並びは見ない。件数は、終わりの日を数えても数えなくてもよい（365か366、短い範囲の試験は9か10） |
| 147 | ポートの確かめに `connect` を使う | `connect_ex` と、`with` で開いた socket も受ける |
| 161 | CSV の列の名前が `Type`、`Timestamp`、`Message` | 大文字と小文字の違いと、`level`、`log_type`、`message type`、`message_type` を同じ列とみなす |
| 211 | 要求のヘッダーが `accept: application/octet-stream`。ファイルを開くのは1回だけで、決まった引数。保存先のフォルダーを作る操作は模擬しない | URL だけを見る。ファイルは開いていればよい。`os.makedirs` は模擬する |
| 287 | JSON の中身が、単語ごとの数 | JSON として読めて、`null` でなければよい。返り値の合計の数は、公式と同じに見る |
| 310 | 平均を丸めない | 差が 0.51 までならよい（整数への丸めも通る） |
| 324 | 終了コードを `poll` で取る | `wait` でも取れるようにし、`communicate` を呼んでもよい |
| 326 | 終了コードを `Popen` の `wait` で取る | `communicate`、`returncode`、`poll`、`with` も受ける |
| 346 | 終了コード1は返し、例外で終わった時だけ `CalledProcessError` を出す | 終了コード1の時は、返しても `CalledProcessError` を出してもよい |
| 368 | 元のフォルダーが空の時に `FileNotFoundError` を出す | どの例外でもよい。例外を出さず、偽の値（`None` や `False`）を返してもよい |

287番は、JSON の中身の正しさをほとんど見なくなる。ほかの問題より甘いので、この1問の差は重く読まない方がよい。

## 確かめた事

`tests/test_bcb_relaxed.py` で、次の2つを12問全部について見ている。

- 模範解答は、緩めた試験でも合格する。
- 何もせず `None` を返すだけの答えは、緩めた試験でも不合格になる。

緩め方は1通りしか試していない。別の緩め方なら、点は変わり得る。
