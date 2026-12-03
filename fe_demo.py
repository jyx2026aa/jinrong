# -*- coding: utf-8 -*-
"""10个体 x 10年 面板数据：演示固定效应到底长什么样（纯标准库实现）"""
import random, math, csv, os

import os as _os
SEED = int(_os.environ.get("SEED", "142"))
random.seed(SEED)
BASE = r"C:\Users\Lenovo\WorkBuddy\2026-10-19-16-30-52"

N, T = 10, 10
YEARS = [2016 + t for t in range(T)]

# ---------------- 1. 生成面板数据 ----------------
# 三组人：0=始终高中学历(3人)  1=在职专升本，样本期内学历从0变1(4人)  2=始终大学学历(3人)
group_of = {}
i = 0
for _ in range(3): group_of[i] = 0; i += 1
for _ in range(4): group_of[i] = 1; i += 1
for _ in range(3): group_of[i] = 2; i += 1

# 专升本的人在第几年拿到学历（0-based 年份下标）
switch, k = {}, 3
for idx in [j for j in range(N) if group_of[j] == 1]:
    switch[idx] = k; k += 2          # 3,5,7,9

ability, e0 = {}, {}
for idx in range(N):
    mu = {0: -0.5, 1: 0.0, 2: 0.5}[group_of[idx]]
    ability[idx] = random.gauss(mu, 0.4)      # 能力：与学历正相关 → 这就是"选择偏差"的来源
    e0[idx] = random.randint(0, 4)            # 入职时的初始工龄

# 工龄逐年累积，但有人会待业/跳槽（每年 +1 的概率 88%），
# 否则 工龄 = t + 初始工龄，在双向 FE 下会被个体哑变量+年份哑变量完美共线
exper_tab = {}
for idx in range(N):
    cur = float(e0[idx]); exper_tab[(idx, 0)] = cur
    for t in range(1, T):
        cur += 1.0 if random.random() < 0.88 else 0.0
        exper_tab[(idx, t)] = cur

TRUE_B_D, TRUE_B_X, TRUE_A, TRUE_G = 0.90, 0.30, 1.20, 0.25

rows = []   # (id, year, t, wage, D, exper)
for idx in range(N):
    for t in range(T):
        if group_of[idx] == 0:   D = 0.0
        elif group_of[idx] == 2: D = 1.0
        else:                    D = 1.0 if t >= switch[idx] else 0.0
        exper = exper_tab[(idx, t)]
        alpha_i = TRUE_A * ability[idx]
        gamma_t = TRUE_G * t
        wage = 3.0 + TRUE_B_D * D + TRUE_B_X * exper + alpha_i + gamma_t + random.gauss(0, 0.40)
        rows.append((idx, YEARS[t], t, wage, D, exper))

# ---------------- 2. 最小二乘工具 ----------------
def mat_inv(A):
    n = len(A)
    M = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-10: return None
        M[c], M[p] = M[p], M[c]
        piv = M[c][c]
        M[c] = [v / piv for v in M[c]]
        for r in range(n):
            if r != c and abs(M[r][c]) > 1e-14:
                f = M[r][c]
                M[r] = [a - f * b for a, b in zip(M[r], M[c])]
    return [row[n:] for row in M]

def ols(X, y):
    n, k = len(y), len(X[0])
    XtX = [[sum(X[r][i] * X[r][j] for r in range(n)) for j in range(k)] for i in range(k)]
    Xty = [sum(X[r][i] * y[r] for r in range(n)) for i in range(k)]
    inv = mat_inv(XtX)
    if inv is None: return None
    beta = [sum(inv[i][j] * Xty[j] for j in range(k)) for i in range(k)]
    fit = [sum(X[r][j] * beta[j] for j in range(k)) for r in range(n)]
    res = [y[r] - fit[r] for r in range(n)]
    rss = sum(e * e for e in res)
    s2 = rss / (n - k)
    se = [math.sqrt(max(s2 * inv[i][i], 0)) for i in range(k)]
    ybar = sum(y) / n
    r2 = 1 - rss / sum((v - ybar) ** 2 for v in y)
    return {"beta": beta, "se": se, "r2": r2, "n": n, "k": k}

y   = [r[3] for r in rows]
D   = [r[4] for r in rows]
X   = [r[5] for r in rows]
ids = [r[0] for r in rows]
ts  = [r[2] for r in rows]

# 模型 A：混合 OLS（完全不管"谁是谁"）
A = ols([[1.0, D[i], X[i]] for i in range(len(y))], y)

# 模型 B：个体固定效应（LSDV，显式加 9 个个体哑变量，丢掉第 1 个人当基准）
def lsdv(with_time):
    Xm = []
    for i in range(len(y)):
        row = [1.0, D[i], X[i]]
        row += [1.0 if ids[i] == j else 0.0 for j in range(1, N)]          # 9 个个体哑变量
        if with_time:
            row += [1.0 if ts[i] == j else 0.0 for j in range(1, T)]       # 9 个时间哑变量
        Xm.append(row)
    return ols(Xm, y)

B = lsdv(False)
C = lsdv(True)

# 模型 B'：个体固定效应 = 去均值（within 变换），验证与 LSDV 完全等价
def demean(v, key):
    g = {}
    for i, kk in enumerate(key): g.setdefault(kk, []).append(v[i])
    m = {kk: sum(vals) / len(vals) for kk, vals in g.items()}
    return [v[i] - m[key[i]] for i in range(len(v))]

yd, Dd, Xd = demean(y, ids), demean(D, ids), demean(X, ids)
Bp = ols([[1.0, Dd[i], Xd[i]] for i in range(len(y))], yd)

# 双向去均值：先去个体均值，再去时间均值，加回总均值
yd2 = demean(yd, ts); Dd2 = demean(Dd, ts); Xd2 = demean(Xd, ts)
Cp = ols([[1.0, Dd2[i], Xd2[i]] for i in range(len(y))], yd2)

# ---------------- 3. 关键诊断：D 的"组内变异"占比 ----------------
def var(v):
    m = sum(v) / len(v); return sum((a - m) ** 2 for a in v) / (len(v) - 1)
share_D = var(Dd) / var(D)
share_X = var(Xd) / var(X)
movers = sum(1 for idx in range(N) if len(set(r[4] for r in rows if r[0] == idx)) > 1)

# ---------------- 4. 陷阱：如果"是否上大学"完全不随时间变 ----------------
Dconst = [1.0 if group_of[r[0]] in (1, 2) else 0.0 for r in rows]   # 恒定：只看最终学历
Dconst_d = demean(Dconst, ids)
max_abs = max(abs(v) for v in Dconst_d)
TRAP_OK = max_abs < 1e-10

# ---------------- 5. 输出 ----------------
L = []
def p(s=""): L.append(str(s))

p("=" * 78)
p("数据：10 个人 × 10 年（2016-2025）= 100 行长表")
p("  y   = 月工资（千元）")
p("  x   = 是否已取得大学学历 D_i t（在职专升本的人样本期内从 0 变 1）")
p("  ctrl= 工龄（年）")
p("  真实数据生成过程: wage = 3.0 + 0.90*D + 0.30*工龄 + alpha_i + 0.25*t + eps")
p("  其中 alpha_i 与学历正相关（能人多半去读了大学）→ 混合OLS必然高估")
p("=" * 78)
p()
p("【长表前 12 行】（员工01 = 始终高中；员工04 = 在职专升本，2019 年起学历生效）")
p(f"{'id':<8}{'年份':<8}{'工资y':>9}{'大学D':>8}{'工龄':>7}")
for r in rows[:12]:
    p(f"{'员工%02d'%(r[0]+1):<8}{r[1]:<8}{r[3]:>9.2f}{r[4]:>8.0f}{r[5]:>7.0f}")
p()
p("【回归结果对比】真实 beta_D = 0.90, beta_工龄 = 0.30")
p(f"{'模型':<26}{'beta_D':>10}{'se':>9}{'beta_工龄':>12}{'se':>9}{'R2':>8}")
for name, m in [("A 混合OLS(无FE)", A), ("B 个体FE(哑变量)", B), ("C 双向FE(哑变量)", C),
                ("B' 个体FE(去均值)", Bp), ("C' 双向FE(去均值)", Cp)]:
    p(f"{name:<26}{m['beta'][1]:>10.3f}{m['se'][1]:>9.3f}{m['beta'][2]:>12.3f}{m['se'][2]:>9.3f}{m['r2']:>8.3f}")
p()
p(f"D 的组内(within)变异占总变异比例 = {share_D:.1%}")
p(f"工龄的组内变异占比               = {share_X:.1%}")
p(f"学历样本期内发生变化的个体数     = {movers} / {N}  → 只有这 {movers} 个人提供了识别信息")
p()
p("【员工04 去均值前后对照】(2019年拿到学历的那位)")
p(f"{'年份':<8}{'y':>8}{'y-ȳᵢ':>9}{'D':>6}{'D-D̄ᵢ':>9}{'工龄':>7}{'工龄-均值':>10}")
for r in [x for x in rows if x[0] == 3]:
    i = rows.index(r)
    p(f"{r[1]:<8}{r[3]:>8.2f}{yd[i]:>9.2f}{r[4]:>6.0f}{Dd[i]:>9.2f}{r[5]:>7.0f}{Xd[i]:>10.2f}")
p()
p("【员工01 去均值前后对照】(始终高中学历，D 从不变)")
p(f"{'年份':<8}{'y':>8}{'y-ȳᵢ':>9}{'D':>6}{'D-D̄ᵢ':>9}{'工龄':>7}{'工龄-均值':>10}")
for r in [x for x in rows if x[0] == 0]:
    i = rows.index(r)
    p(f"{r[1]:<8}{r[3]:>8.2f}{yd[i]:>9.2f}{r[4]:>6.0f}{Dd[i]:>9.2f}{r[5]:>7.0f}{Xd[i]:>10.2f}")
p()
p("=" * 78)
p("【致命陷阱】如果 x 完全不随时间变（改成'最终是否上过大学'）")
p(f"  去均值后 D 那一列的最大绝对值 = {max_abs:.2e}  → 整列 {'恒等于 0' if TRAP_OK else '不为0'}")
p("  → 与个体哑变量完全共线，beta_D 根本估不出来（软件会 drop / 报 NaN）")
p("=" * 78)

txt = "\n".join(L)
open(os.path.join(BASE, "fe_results.txt"), "w", encoding="utf-8").write(txt)

# ---------------- 6. 导出 CSV ----------------
with open(os.path.join(BASE, "panel_wage_data.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["个体id", "姓名", "年份", "工资y_千元", "大学学历D", "工龄", "分组"])
    gname = {0: "始终高中", 1: "在职专升本", 2: "始终大学"}
    for r in rows:
        w.writerow([r[0] + 1, "员工%02d" % (r[0] + 1), r[1], round(r[3], 3), int(r[4]), int(r[5]),
                    gname[group_of[r[0]]]])

# ---------------- 7. 导出 HTML 讲义 ----------------
def num(v, d=3): return f"{v:.{d}f}"
def cls(v, thr=0.05):
    return "good" if abs(v - TRUE_B_D) < thr else ("bad" if abs(v - TRUE_B_D) > 0.3 else "warn")

H = []
H.append("""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>固定效应在一个回归方程里长什么样</title>
<style>
:root{--bg:#f7f8fa;--card:#fff;--line:#e3e6ea;--tx:#1b1f24;--tx2:#5b6572;--acc:#2563eb;--red:#d92d20;--grn:#0f9d58;--amb:#b45309}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--tx);font:15px/1.75 -apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;padding:32px 20px 80px}
.wrap{max-width:1080px;margin:0 auto}
h1{font-size:26px;margin:0 0 6px}
h2{font-size:19px;margin:38px 0 12px;padding-left:11px;border-left:4px solid var(--acc)}
h3{font-size:15px;margin:22px 0 8px;color:var(--tx2)}
.lead{color:var(--tx2);margin:0 0 24px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:20px 22px;margin:14px 0}
.eq{font:15px/2.4 "SFMono-Regular",Consolas,"Liberation Mono",monospace;background:#f2f4f7;border:1px solid var(--line);border-radius:9px;padding:14px 18px;margin:10px 0;overflow-x:auto;white-space:nowrap}
.eq .hl{color:var(--acc);font-weight:700}
.eq .red{color:var(--red);font-weight:700}
.eq .grn{color:var(--grn);font-weight:700}
.eq .amb{color:var(--amb);font-weight:700}
table{border-collapse:collapse;width:100%;font:13px/1.6 Consolas,"SFMono-Regular",monospace;margin:10px 0}
th,td{border:1px solid var(--line);padding:5px 8px;text-align:right;white-space:nowrap}
th{background:#eef1f5;font-weight:600;text-align:center}
td:first-child,th:first-child{text-align:left}
tbody tr:nth-child(even){background:#fafbfc}
.scroll{overflow-x:auto}
.tag{display:inline-block;padding:1px 8px;border-radius:20px;font-size:12px;font-weight:600}
.t-good{background:#e7f6ec;color:var(--grn)} .t-bad{background:#fdeceb;color:var(--red)} .t-warn{background:#fdf3e3;color:var(--amb)}
.good{color:var(--grn);font-weight:700} .bad{color:var(--red);font-weight:700} .warn{color:var(--amb);font-weight:700}
.note{background:#fff8e6;border:1px solid #f2d9a0;border-radius:9px;padding:13px 16px;margin:12px 0;font-size:14px}
.key{background:#eef4ff;border:1px solid #c7d9ff;border-radius:9px;padding:13px 16px;margin:12px 0;font-size:14px}
.k{font-weight:700;color:var(--acc)}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:14px}
@media(max-width:760px){.grid2{grid-template-columns:1fr}}
.mono{font-family:Consolas,monospace}
.small{font-size:13px;color:var(--tx2)}
</style></head><body><div class="wrap">
<h1>固定效应，在一个回归方程里到底长什么样</h1>
<p class="lead">10 个人 × 10 年（2016–2025）= 100 行。<b>y</b> = 月工资（千元），<b>x</b> = 是否已取得大学学历，<b>控制变量</b> = 工龄。</p>
""")

H.append(f"""<div class="key"><b>一句话先说结论：</b>固定效应就是给每个人（或每年）<b>单独发一个截距</b>。
它把"人与人之间那些永远不变的差异"整个吃掉，只拿<b>同一个人自己跟自己比</b>的信息来估系数。
所以——<span class="k">如果你的 x 在一个人身上从来不变，个体固定效应下它就被吃得一干二净，系数根本估不出来。</span></div>""")

H.append("<h2>1. 数据长什么样（长表 long format）</h2>")
H.append('<div class="card"><div class="scroll"><table><thead><tr><th>个体</th><th>年份</th><th>工资 y</th><th>大学 D</th><th>工龄</th><th>分组</th></tr></thead><tbody>')
gname = {0: "始终高中", 1: "在职专升本", 2: "始终大学"}
for r in rows[:20]:
    H.append(f'<tr><td>员工{r[0]+1:02d}</td><td>{r[1]}</td><td>{r[3]:.2f}</td><td>{int(r[4])}</td><td>{int(r[5])}</td><td>{gname[group_of[r[0]]]}</td></tr>')
H.append(f'</tbody></table></div><p class="small">（展示前 20 行，共 100 行。完整数据在 <span class="mono">panel_wage_data.csv</span>）</p></div>')

H.append("""<div class="card"><h3>面板数据结构：同一个人被观测 10 次</h3>
<div class="eq">个体 i = 1,2,...,10  ──┬─ t=2016  (y_i,2016 , D_i,2016 , 工龄_i,2016)
                       ├─ t=2017  (y_i,2017 , D_i,2017 , 工龄_i,2017)
                       ├─  ...
                       └─ t=2025  (y_i,2025 , D_i,2025 , 工龄_i,2025)</div>
<p class="small">100 行 = 10 人 × 10 年。<b>固定效应之所以可能，就是因为同一个 i 出现了不止一次。</b>如果每个人只有 1 行（截面数据），加个体固定效应等于给每个观测一个专属参数，样本当场被吃光。</p></div>""")

H.append("<h2>2. 四个方程，一个比一个多地加东西</h2>")
H.append(f"""<div class="card">
<h3>A. 混合 OLS（把 100 行当成 100 个互不相干的人）</h3>
<div class="eq">工资<span class="mono">_it</span> = β₀ + <span class="hl">β₁</span>·大学<span class="mono">_it</span> + β₂·工龄<span class="mono">_it</span> + ε<span class="mono">_it</span></div>
<p class="small">隐含假设：所有人共用同一个起跑线 β₀。但"能人多半去读了大学"，能力被塞进了 ε 里，和大学学历相关 → β₁ 被污染。</p>

<h3>B. 个体固定效应（+ 每个人一个专属截距 α_i）</h3>
<div class="eq">工资<span class="mono">_it</span> = <span class="hl">β₁</span>·大学<span class="mono">_it</span> + β₂·工龄<span class="mono">_it</span> + <span class="red">α_i</span> + ε<span class="mono">_it</span></div>
<div class="eq">展开就是：工资<span class="mono">_it</span> = <span class="hl">β₁</span>·大学<span class="mono">_it</span> + β₂·工龄<span class="mono">_it</span> + <span class="red">α₁·P₁ + α₂·P₂ + … + α₁₀·P₁₀</span> + ε<span class="mono">_it</span></div>
<p class="small"><span class="mono">P₁…P₁₀</span> 是 10 个人头哑变量。放进软件时要<b>丢掉一个当基准</b>（否则和截距完全共线），所以实际是 <b>9 列</b>。α_i 吸收了能力、家庭背景、性别……<b>一切不随时间变的个人特征</b>。</p>

<h3>C. 双向固定效应（+ 每年一个专属截距 γ_t）</h3>
<div class="eq">工资<span class="mono">_it</span> = <span class="hl">β₁</span>·大学<span class="mono">_it</span> + β₂·工龄<span class="mono">_it</span> + <span class="red">α_i</span> + <span class="grn">γ_t</span> + ε<span class="mono">_it</span></div>
<div class="eq">展开：… + <span class="red">α₂·P₂ + … + α₁₀·P₁₀</span> + <span class="grn">γ₂₀₁₇·Y₂₀₁₇ + … + γ₂₀₂₅·Y₂₀₂₅</span> + ε<span class="mono">_it</span></div>
<p class="small">γ_t 吸收了通胀、行业景气、普调工资这些<b>所有人共同承受的年份冲击</b>。同样丢一个基准年 → <b>9 列</b>。这就是现在论文里的标配。</p>
</div>""")

H.append("<h2>3. 那 9+9 列哑变量，在数据里长这样</h2>")
H.append('<div class="card"><div class="scroll"><table><thead><tr><th>行</th><th>截距</th><th>大学D</th><th>工龄</th>')
H.append("".join(f"<th>P{j+1:02d}</th>" for j in range(1, N)))
H.append("".join(f"<th>Y{2016+j}</th>" for j in range(1, T)))
H.append("</tr></thead><tbody>")
for i in list(range(0, 3)) + list(range(30, 33)) + list(range(90, 93)):
    r = rows[i]
    tds = [f"<td>{r[0]+1:02d}/{r[1]}</td>", "<td>1</td>", f"<td>{int(r[4])}</td>", f"<td>{int(r[5])}</td>"]
    tds += [f'<td class="{"bad" if ids[i]==j else ""}">{1 if ids[i]==j else 0}</td>' for j in range(1, N)]
    tds += [f'<td class="{"good" if ts[i]==j else ""}">{1 if ts[i]==j else 0}</td>' for j in range(1, T)]
    H.append("<tr>" + "".join(tds) + "</tr>")
H.append('</tbody></table></div><p class="small">红色=该行的个体哑变量点亮；绿色=年份哑变量点亮。每一行在"个体哑变量区"恰好有 1 个 1（或全 0，如果他是被丢掉的那个基准个体），在"年份哑变量区"也恰好有 1 个 1（或全 0）。<b>这就是"固定效应"的全部物理形态：一堆 0/1 列。</b></p></div>')

H.append("<h2>4. 估出来差多少</h2>")
H.append('<div class="card"><table><thead><tr><th>模型</th><th>β₁（大学）</th><th>标准误</th><th>β₂（工龄）</th><th>标准误</th><th>真值</th></tr></thead><tbody>')
for name, m, tag in [("A 混合 OLS（无 FE）", A, "t-bad"), ("B 个体 FE（9 个个体哑变量）", B, "t-good"),
                     ("C 双向 FE（9+9 个哑变量）", C, "t-good"),
                     ("B′ 个体 FE（去均值法）", Bp, "t-good"), ("C′ 双向 FE（去均值法）", Cp, "t-good")]:
    c = cls(m["beta"][1])
    H.append(f'<tr><td>{name}</td><td class="{c}">{num(m["beta"][1])}</td><td>{num(m["se"][1])}</td>'
             f'<td>{num(m["beta"][2])}</td><td>{num(m["se"][2])}</td><td><span class="tag {tag}">真值 0.90</span></td></tr>')
H.append('</tbody></table>')
H.append(f"""<p class="small">• 真实数据生成过程里 β₁ = 0.90（大学学历带来 900 元/月）。<br>
• 混合 OLS 给出 <b class="bad">{num(A['beta'][1])}</b> —— 严重高估，因为它把"能力强的人既去读大学、工资也本来就高"这部分<b>算进了大学的功劳</b>。<br>
• 一旦加个体 FE，立刻回到 <b class="good">{num(B['beta'][1])}</b>，几乎就是真值。<br>
• 注意标准误：FE 的 se（{num(B['se'][1])}）比混合 OLS（{num(A['se'][1])}）大 —— <b>因为你扔掉了大部分信息，只留组内变异，代价就是不精确。</b><br>
• B 与 B′、C 与 C′ 系数完全相同 → <b>"加哑变量"和"去均值"是同一件事的两种写法</b>。</p></div>""")

H.append("<h2>5. 去均值（within 变换）：把每个人的 10 行，减掉他自己的平均</h2>")
H.append("""<div class="card">
<div class="eq">工资<span class="mono">_it</span> − <span class="mono">w̄ᵢ</span> = <span class="hl">β₁</span>·(大学<span class="mono">_it</span> − <span class="mono">D̄ᵢ</span>) + β₂·(工龄<span class="mono">_it</span> − <span class="mono">x̄ᵢ</span>) + (ε<span class="mono">_it</span> − <span class="mono">ε̄ᵢ</span>)</div>
<p class="small">减掉个人均值的同时，α_i 因为不随时间变，<b>直接被减没了</b>：α_i − α_i = 0。这就是"控制固定效应"的全部数学。</p>
<div class="grid2">""")
for who, title in [(3, "员工04（2019 年拿到学历 —— 有信息）"), (0, "员工01（始终高中学历 —— 零信息）")]:
    H.append(f'<div><h3>{title}</h3><div class="scroll"><table><thead><tr><th>年份</th><th>y</th><th>y−ȳᵢ</th><th>D</th><th>D−D̄ᵢ</th><th>工龄</th><th>工龄−均值</th></tr></thead><tbody>')
    for r in [x for x in rows if x[0] == who]:
        i = rows.index(r)
        hl = ' class="good"' if abs(Dd[i]) > 1e-9 else ''
        H.append(f'<tr><td>{r[1]}</td><td>{r[3]:.2f}</td><td>{yd[i]:+.2f}</td><td>{int(r[4])}</td>'
                 f'<td{hl}>{Dd[i]:+.2f}</td><td>{int(r[5])}</td><td>{Xd[i]:+.2f}</td></tr>')
    H.append("</tbody></table></div></div>")
H.append(f"""</div>
<div class="note"><b>看这两张表的差别：</b>员工04 的 <span class="mono">D−D̄ᵢ</span> 有正有负（学历变了 → 有波动 → 能估 β₁）；
员工01 的 <span class="mono">D−D̄ᵢ</span> <b>整列全是 0.00</b>（学历从没变 → 减完自己就没了 → 对 β₁ 零贡献）。
个体固定效应下，<b>只有"变过的人"在说话，"没变过的人"被静音。</b></div></div>""")

H.append(f"""<h2>6. 那个 90% 的人都会踩的坑</h2>
<div class="card">
<div class="note"><b>坑：</b>你真正想问的"上大学对工资的影响"，如果"是否上大学"在样本里<b>对每个人都是常数</b>（18 岁定终身，10 年观测期里从没变过），
那么个体固定效应<b>在数学上无法估计它</b>。</div>
<p class="small">我们把 x 换成恒定的"最终是否上过大学"，再做去均值，得到那一列的最大绝对值 = <span class="mono">{max_abs:.2e}</span>。</p>
<div class="eq">大学<span class="mono">_it</span> − <span class="mono">大学̄ᵢ</span> ≡ 0　（因为 大学<span class="mono">_it</span> = 大学<span class="mono">_i</span> 恒定）<br>
⇒ 这一列全是 0 ⇒ 与个体哑变量<b>完全共线</b> ⇒ (X'X) 不可逆 ⇒ β₁ <span class="red">估不出来</span></div>
<p class="small">软件表现：Stata 直接 <span class="mono">omitted</span>；R/Python 给一个 NaN 或随便丢掉一列。<b>这不是 bug，是你的识别策略错了。</b></p>
<div class="key">怎么办？<br>
① 换识别策略：用 <b>DID / 事件研究</b>（上面"在职专升本"就是这个思路 —— 学历真的变了）；<br>
② 或者<b>别用个体 FE</b>，改用随机效应 / 加可观测的控制变量去逼近能力；<br>
③ 或者换一个随时间变的 x（培训时长、加班时长、是否晋升、所在城市）。</div>
<p class="small">本例中，D 的组内变异只占总变异的 <b>{share_D:.1%}</b>，10 个人里只有 <b>{movers}</b> 个人的学历发生过变化 ——
<b>全部识别信息就来自这 {movers} 个人。</b>这就是 FE 标准误变大的原因。</p></div>""")

H.append("""<h2>7. 记住这三句就够了</h2>
<div class="card">
<p><b>① 长什么样：</b>方程里多一个 <span class="mono">α_i</span>（和/或 <span class="mono">γ_t</span>），实操就是往设计矩阵里塞 9 个（或 9+9 个）0/1 哑变量列。</p>
<p><b>② 它在干嘛：</b>把每个个体（每年）的平均水平整个吸走，只用"个体内部的波动"来估系数。等价于先对每个变量做<b>去均值</b>再回归。</p>
<p><b>③ 代价与前提：</b>只有<b>随时间/随个体变化</b>的 x 才能被估；不变的部分会被吸干。同时标准误会变大，因为可用的变异变少了。</p>
</div>
<p class="small" style="text-align:center;margin-top:30px">数据由固定效应演示脚本生成，真实系数 β₁=0.90（大学）、β₂=0.30（工龄）</p>
</div></body></html>""")

open(os.path.join(BASE, "fixed_effects_demo.html"), "w", encoding="utf-8").write("".join(H))
print(f"SEED={SEED} A_D={A['beta'][1]:.3f} B_D={B['beta'][1]:.3f} C_D={C['beta'][1]:.3f} C_X={C['beta'][2]:.3f} C_se={C['se'][1]:.3f}")
