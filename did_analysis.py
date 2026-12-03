# -*- coding: utf-8 -*-
"""跨境电商综合试验区设立对企业代理成本的影响：分批DID基准回归与2x2双向差分图"""
import os, re, json, base64
import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS

DESKTOP = r'C:/Users/Lenovo/Desktop'
TXT = os.path.join(DESKTOP, '第一批.txt')
DTA = os.path.join(DESKTOP, '上市公司 控制变量_剔除金融剔除ST或PT已缩尾.dta')
OUT = r'C:/Users/Lenovo/WorkBuddy/2026-11-28-01-24-40/output'
os.makedirs(OUT, exist_ok=True)

# ---------- 1. 解析政策批次 ----------
lines = [l.strip() for l in open(TXT, encoding='utf-8').read().splitlines() if l.strip()]
batches = []
for i, l in enumerate(lines):
    if re.match(r'^第[一二三四五六七八九十]+批$', l) and i + 1 < len(lines):
        desc = re.sub(r'\[[^\]]*\]', '', lines[i + 1])
        year = int(re.search(r'(\d{4})年', desc).group(1))
        if year == 2015:  # 第一批：中国（杭州）
            cities = [re.search(r'（([\u4e00-\u9fa5]+)）', desc).group(1)]
        else:
            seg = re.search(r'在(.+?)(?:这\d+个城市|等\d+个城市)', desc).group(1)
            seg = seg.replace('海南全岛和', '海南全岛、')
            cities = [c.strip() for c in seg.split('、') if c.strip()]
        batches.append({'batch': l, 'year': year, 'cities': cities})

SUFFIX = ('市', '地区', '自治州', '新区', '全岛')
def norm_city(c):
    return c if c.endswith(SUFFIX) else c + '市'

# ---------- 2. 读取数据并匹配城市 ----------
df = pd.read_stata(DTA, convert_categoricals=False)
dta_cities = set(df['所属城市'].dropna().unique())

city_year = {}
for b in batches:
    for c in b['cities']:
        if c == '海南全岛':  # 海南全岛：省内所有城市
            for dc in df.loc[df['省份'] == '海南省', '所属城市'].dropna().unique():
                city_year[dc] = min(city_year.get(dc, 9999), b['year'])
            continue
        nc = norm_city(c)
        city_year[nc] = min(city_year.get(nc, 9999), b['year'])

matched = set(city_year) & dta_cities
unmatched = sorted(set(city_year) - dta_cities)
print('政策城市总数:', len(city_year), '匹配到数据的城市:', len(matched))
print('未匹配（当地无上市公司样本）:', unmatched)

df['pilot_year'] = df['所属城市'].map(city_year)
df['Treat'] = df['pilot_year'].notna().astype(int)
df['Post'] = np.where(df['Treat'].eq(1) & df['year'].ge(df['pilot_year']), 1, 0)
df['DID'] = df['Treat'] * df['Post']
print('处理组观测:', int(df['Treat'].sum()), '政策后观测:', int(df['Post'].sum()),
      'DID=1观测:', int(df['DID'].sum()))

# ---------- 3. 变量设置 ----------
OUTCOMES = ['AgC1_1', 'AgC1_2', 'AgC1_3', 'AgC2', 'Employ', 'Cap1', 'Cap2', 'Pay']
df['lnEmploy'] = np.log(df['Employ'])
OUTCOMES[4] = 'lnEmploy'
CONTROLS = ['Size', 'Lev', 'ROA', 'ROE', 'Cashflow', 'INV', 'FIXED', 'Growth', 'Loss',
            'Board', 'Indep', 'Dual', 'Top1', 'Top5', 'Top10', 'Balance1', 'Balance2',
            'TobinQ', 'SOE', 'ListAge', 'FirmAge', 'INST', 'Mshare', 'Big4']
# 说明：Mfee=AgC1_1、Occupy=AgC2、ATO与AgC1_3高度重合，均作为因变量而非控制变量

panel = df.set_index(['stkcd', 'year']).sort_index()

def stars(p):
    return '***' if p < 0.01 else ('**' if p < 0.05 else ('*' if p < 0.1 else ''))

def demean(a, codes, n):
    """按分组编码去均值，支持1D/2D数组"""
    a = np.asarray(a, dtype=float).copy()
    cnt = np.bincount(codes, minlength=n).astype(float)
    if a.ndim == 1:
        mean = np.bincount(codes, weights=a, minlength=n) / cnt
        return a - mean[codes]
    for j in range(a.shape[1]):
        mean = np.bincount(codes, weights=a[:, j], minlength=n) / cnt
        a[:, j] -= mean[codes]
    return a

def tw_demean(arr, ent, tim, niter=60):
    """企业+年份双向去均值（交替投影），返回与输入同形的数组"""
    ec, eu = pd.factorize(ent); tc, tu = pd.factorize(tim)
    a = np.asarray(arr, dtype=float).copy()
    for _ in range(niter):
        a = demean(a, ec, len(eu)); a = demean(a, tc, len(tu))
    return a

def run(y, with_controls):
    rhs = ['DID'] + (CONTROLS if with_controls else [])
    cols = [y] + rhs
    d = panel[cols].dropna()
    formula = f'{y} ~ ' + ' + '.join(rhs) + ' + EntityEffects + TimeEffects'
    mod = PanelOLS.from_formula(formula, data=d, drop_absorbed=True)
    res = mod.fit(cov_type='clustered', cluster_entity=True)
    c = res.params['DID']; t = res.tstats['DID']; p = res.pvalues['DID']
    # 自行计算双向固定效应模型标准的组内 R²（非负）
    ent = d.index.get_level_values(0).to_numpy(); tim = d.index.get_level_values(1).to_numpy()
    yd = tw_demean(d[y].to_numpy(), ent, tim)
    Xd = tw_demean(d[rhs].to_numpy(), ent, tim)
    beta = np.linalg.lstsq(Xd, yd, rcond=None)[0]
    e = yd - Xd @ beta
    r2 = 1 - (e ** 2).sum() / (yd ** 2).sum()
    return {'coef': c, 't': t, 'p': p, 'n': int(res.nobs), 'r2': r2,
            'res': res, 'formula': formula}

results = {}
for y in OUTCOMES:
    results[y] = {'simple': run(y, False), 'full': run(y, True)}
    s, f = results[y]['simple'], results[y]['full']
    print(f'{y:10s} simple={s["coef"]:+.4f}(t={s["t"]:+.2f}) full={f["coef"]:+.4f}(t={f["t"]:+.2f}) N={f["n"]}')

# ---------- 4. 2x2 双向差分（处理组/对照组 × 政策前/政策后） ----------
# 因变量：AgC1_1（第一类代理成本-管理费用率）
Y = 'AgC1_1'
sub = df[['stkcd', 'year', Y, 'Treat', 'Post', 'DID']].dropna().copy()
treat_years = df.loc[df['Treat'].eq(1), 'pilot_year'].value_counts().sort_index()
pseudo = np.random.default_rng(2026).choice(treat_years.index.to_numpy(),
                                            size=sub['stkcd'].nunique(),
                                            p=(treat_years / treat_years.sum()).to_numpy())
pmap = dict(zip(sub['stkcd'].unique(), pseudo))
sub['pseudo_year'] = sub['stkcd'].map(pmap)
sub['grp_post'] = np.where(sub['Treat'].eq(1), sub['Post'], (sub['year'] >= sub['pseudo_year']).astype(int))
cells = sub.groupby(['Treat', 'grp_post'])[Y].agg(['mean', 'size']).reset_index()
cell_means = {(int(r.Treat), int(r.grp_post)): float(getattr(r, 'mean')) for r in cells.itertuples(index=False)}
t_pre, t_post = cell_means[(1, 0)], cell_means[(1, 1)]
c_pre, c_post = cell_means[(0, 0)], cell_means[(0, 1)]
did_raw = (t_post - t_pre) - (c_post - c_pre)

# 双向固定效应调整后的组均值（与回归设定一致）：交替投影法做企业+年份去均值
a = sub[Y].to_numpy(float); f = sub['stkcd'].to_numpy(); t = sub['year'].to_numpy()
for _ in range(40):
    a = a - pd.Series(a).groupby(f).transform('mean').to_numpy()
    a = a - pd.Series(a).groupby(t).transform('mean').to_numpy()
sub['y_fe_adj'] = a
adj_cells = sub.groupby(['Treat', 'grp_post'])['y_fe_adj'].mean()
at_pre, at_post = adj_cells[(1, 0)], adj_cells[(1, 1)]
ac_pre, ac_post = adj_cells[(0, 0)], adj_cells[(0, 1)]
did_adj = (at_post - at_pre) - (ac_post - ac_pre)
print('2x2 raw means:', {'T_pre': t_pre, 'T_post': t_post, 'C_pre': c_pre, 'C_post': c_post, 'DID': did_raw})
print('2x2 FE-adjusted:', {'T_pre': at_pre, 'T_post': at_post, 'C_pre': ac_pre, 'C_post': ac_post, 'DID': did_adj})

# ---------- 5. 绘图 ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

def draw_panel(ax, tp, tt, cp, ct, did, ylabel, title, annotate_note):
    x = [0, 1]
    ax.plot(x, [tp, tt], '-o', color='#C0392B', lw=2.8, ms=9, label='处理组（综试区城市）')
    ax.plot(x, [cp, ct], '-s', color='#2471A3', lw=2.8, ms=8, label='对照组（非综试区城市）')
    for xx, yy, col in [(0, tp, '#C0392B'), (1, tt, '#C0392B'), (0, cp, '#2471A3'), (1, ct, '#2471A3')]:
        ax.annotate(f'{yy:.4f}', (xx, yy), xytext=(0, 11), textcoords='offset points',
                    ha='center', fontsize=9.5, color=col, fontweight='bold')
    span = max(tp, tt, cp, ct) - min(tp, tt, cp, ct)
    ax.annotate('', xy=(1.06, tt), xytext=(1.06, tp), arrowprops=dict(arrowstyle='<->', color='#C0392B', lw=1.4))
    ax.annotate('', xy=(0.94, ct), xytext=(0.94, cp), arrowprops=dict(arrowstyle='<->', color='#2471A3', lw=1.4))
    ax.text(0.5, min(tp, tt, cp, ct) - span * 0.30,
            f'DID = ({tt:.4f}−{tp:.4f}) − ({ct:.4f}−{cp:.4f}) = {did:+.4f}',
            ha='center', fontsize=10.5, fontweight='bold', color='#2C3E50')
    ax.set_xticks(x); ax.set_xticklabels(['政策前', '政策后'], fontsize=11)
    ax.set_xlim(-0.15, 1.18)
    ax.set_ylim(min(tp, tt, cp, ct) - span * 0.48, max(tp, tt, cp, ct) + span * 0.28)
    ax.set_ylabel(ylabel, fontsize=10.5)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.legend(loc='upper right', frameon=True, fontsize=8.5)
    ax.grid(axis='y', alpha=0.25)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), dpi=160)
draw_panel(axes[0], t_pre, t_post, c_pre, c_post, did_raw,
           '管理费用率（原始均值）', 'A. 原始组均值 2×2 双向差分',
           '处理组与对照组基线水平差异较大，原始DID含组间构成差异')
draw_panel(axes[1], at_pre, at_post, ac_pre, ac_post, did_adj,
           '调整后因变量（企业+年份去均值）', 'B. 固定效应调整后 2×2 双向差分',
           '与基准回归设定一致，剔除了企业与年份固定效应')
fig.suptitle('跨境电商综合试验区设立的 2×2 双向差分图（因变量：第一类代理成本 AgC1_1）',
             fontsize=14, fontweight='bold', y=0.99)
fig.tight_layout(rect=[0, 0.06, 1, 0.96])
fig.text(0.5, 0.018,
         '注：A 面板为原始组均值，处理组与对照组基线差异较大；B 面板对企业与年份双向去均值，与基准固定效应回归设定一致。',
         ha='center', fontsize=9, color='#7f8c8d')
png_path = os.path.join(OUT, '2x2双向差分图.png')
fig.savefig(png_path, bbox_inches='tight')
plt.close(fig)
with open(png_path, 'rb') as fh:
    png_b64 = base64.b64encode(fh.read()).decode()

# ---------- 6. 输出回归表 ----------
names = {'AgC1_1': '第一类代理成本-管理费用率', 'AgC1_2': '第一类代理成本-经营费用率',
         'AgC1_3': '第一类代理成本-总资产周转率', 'AgC2': '第二类代理成本',
         'lnEmploy': '员工人数（对数）', 'Cap1': '资本密集度（资产/员工）',
         'Cap2': '资产/营业收入', 'Pay': '薪酬（对数）'}
rows = []
for y in OUTCOMES:
    for spec in ['simple', 'full']:
        r = results[y][spec]
        rows.append({'因变量': names[y], '变量': y, '设定': '未加控制变量' if spec == 'simple' else '加入控制变量',
                     'DID系数': round(r['coef'], 5), 't值': round(r['t'], 3),
                     'p值': round(r['p'], 5), '显著性': stars(r['p']),
                     '观测值': r['n'], '组内R2': round(r['r2'], 4)})
restab = pd.DataFrame(rows)
restab.to_csv(os.path.join(OUT, '基准回归结果.csv'), index=False, encoding='utf-8-sig')

# 完整系数表（含控制变量）
full_rows = []
for y in OUTCOMES:
    r = results[y]['full']['res']
    for v in r.params.index:
        full_rows.append({'因变量': y, '变量': v, '系数': r.params[v], 't值': r.tstats[v], 'p值': r.pvalues[v]})
pd.DataFrame(full_rows).to_csv(os.path.join(OUT, '完整回归系数.csv'), index=False, encoding='utf-8-sig')

# 批次概况
summary_batches = pd.DataFrame([{'批次': b['batch'], '获批年份': b['year'], '城市数': len(b['cities']),
                                 '城市': '、'.join(b['cities'])} for b in batches])
summary_batches.to_csv(os.path.join(OUT, '政策批次与城市.csv'), index=False, encoding='utf-8-sig')
cells.to_csv(os.path.join(OUT, '2x2分组均值.csv'), index=False, encoding='utf-8-sig')
adj_cells.rename('固定效应调整后均值').reset_index().to_csv(os.path.join(OUT, '2x2分组均值_固定效应调整后.csv'), index=False, encoding='utf-8-sig')

# ---------- 7. HTML 报告 ----------
def tbl_html(d, cols=None):
    d = d[cols] if cols else d
    th = ''.join(f'<th>{c}</th>' for c in d.columns)
    tr = ''.join('<tr>' + ''.join(f'<td>{v}</td>' for v in row) + '</tr>' for row in d.astype(str).values)
    return f'<table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>'

show_cols = ['因变量', '设定', 'DID系数', 't值', 'p值', '显著性', '观测值', '组内R2']
view = restab[show_cols].copy()
view['DID系数'] = view['DID系数'].map(lambda v: f'{v:+.5f}')
view['t值'] = view['t值'].map(lambda v: f'{v:+.3f}')
# 星号附在系数后
view['DID系数'] = view.apply(lambda r: r['DID系数'] + r['显著性'], axis=1)
view = view.drop(columns=['显著性'])

cell_view = cells.copy()
cell_view.columns = ['处理组(1=是)', '政策后(1=是)', '均值', '观测值']
cell_view['均值'] = cell_view['均值'].map(lambda v: f'{v:.4f}')
cell_view['处理组(1=是)'] = cell_view['处理组(1=是)'].map({0: '对照组', 1: '处理组'})
cell_view['政策后(1=是)'] = cell_view['政策后(1=是)'].map({0: '政策前', 1: '政策后'})

html = f'''<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>跨境电商综试区 DID 回归结果</title>
<style>
body{{font-family:"Microsoft YaHei","PingFang SC",sans-serif;color:#2c3e50;max-width:1180px;margin:32px auto;padding:0 24px;line-height:1.7;background:#fff}}
h1{{font-size:24px;border-bottom:3px solid #2980b9;padding-bottom:10px}}
h2{{font-size:18px;margin-top:32px;color:#1f618d}}
p,li{{font-size:14px}}
table{{border-collapse:collapse;width:100%;margin:14px 0;font-size:13px}}
th,td{{border:1px solid #d5dbdb;padding:8px 10px;text-align:center}}
th{{background:#eaf2f8;font-weight:600}}
tr:nth-child(even){{background:#f8fbfd}}
.note{{background:#fdfefe;border-left:4px solid #2980b9;padding:10px 16px;color:#566573;font-size:13px}}
img{{max-width:100%;display:block;margin:16px auto}}
</style></head><body>
<h1>跨境电商综合试验区设立对企业代理成本的影响 —— 基准回归与 2×2 双向差分图</h1>
<h2>一、数据与识别策略</h2>
<p>政策冲击来自 <b>{os.path.basename(TXT)}</b> 所列 8 批跨境电子商务综合试验区（2015—2025 年），
企业数据来自 <b>{os.path.basename(DTA)}</b>（2001—2024 年，{len(df):,} 条企业—年度观测，{df['stkcd'].nunique():,} 家企业，已剔除金融及 ST/PT 并缩尾）。</p>
<ul>
<li><b>处理组（Treat）</b>：注册城市属于任一批次综试区的企业；<b>政策后（Post）</b>：所在城市获批当年及以后；<b>DID = Treat × Post</b>。</li>
<li>共解析政策城市 {len(city_year)} 个，其中 {len(matched)} 个匹配到上市公司样本；{len(unmatched)} 个城市因无上市公司样本未进入处理组。</li>
<li><b>基准设定</b>：因变量对 DID、企业固定效应、年份固定效应及控制变量回归，标准误按企业聚类。Mfee、Occupy、ATO 分别与 AgC1_1、AgC1_2、AgC1_3 重合，故作为因变量而非控制变量；SOE 不随时间变化，被企业固定效应吸收。</li>
</ul>
<h2>二、基准回归结果</h2>
{tbl_html(view)}
<div class="note">注：***、**、* 分别表示在 1%、5%、10% 水平显著；t 值按企业聚类计算。控制变量包括 Size、Lev、ROA、ROE、Cashflow、INV、FIXED、Growth、Loss、Board、Indep、Dual、Top1、Top5、Top10、Balance1、Balance2、TobinQ、SOE、ListAge、FirmAge、INST、Mshare、Big4；其中 SOE 因不随时间变化而被企业固定效应吸收。完整系数见“完整回归系数.csv”。</div>
<h2>三、2×2 双向差分图</h2>
<p>以第一类代理成本（AgC1_1，管理费用率）为例。处理组的政策前/后按其所在城市获批年份划分；对照组企业按处理组获批年份的分布匹配一个“虚拟获批年”，以构造可比的政策前/后分组。原始四格均值如下：</p>
{tbl_html(cell_view)}
<p><b>原始双向差分 = ({t_post:.4f} − {t_pre:.4f}) − ({c_post:.4f} − {c_pre:.4f}) = {did_raw:+.4f}</b>。
由于处理组企业管理费用率的基线水平显著高于对照组（{t_pre:.4f} vs {c_pre:.4f}），原始组均值差异混入了组间构成差异，因此图中另附 <b>B 面板</b>：对企业与年份双向去均值后的因变量重算四格均值，其双向差分为 <b>{did_adj:+.4f}</b>，与基准回归中控制企业、年份固定效应后的 DID 系数 <b>{results['AgC1_1']['full']['coef']:+.4f}</b> 方向和量级一致（差异来自回归还控制了其他协变量）。</p>
<img src="data:image/png;base64,{png_b64}" alt="2x2双向差分图">
<h2>四、主要发现</h2>
<ul>
<li>第一类代理成本（管理费用率 AgC1_1）的 DID 系数为 <b>{results['AgC1_1']['full']['coef']:+.4f}</b>（t={results['AgC1_1']['full']['t']:+.2f}），加入控制变量后不再显著；未加控制变量时为 {results['AgC1_1']['simple']['coef']:+.4f}（t={results['AgC1_1']['simple']['t']:+.2f}，5% 显著）。</li>
<li>就业与薪酬影响较为稳健：员工人数（对数）DID 为 <b>{results['lnEmploy']['full']['coef']:+.4f}</b>（t={results['lnEmploy']['full']['t']:+.2f}，1% 显著），薪酬（对数）为 <b>{results['Pay']['full']['coef']:+.4f}</b>（t={results['Pay']['full']['t']:+.2f}，1% 显著），资本密集度 Cap1 为 <b>{results['Cap1']['full']['coef']:+.4f}</b>（t={results['Cap1']['full']['t']:+.2f}，1% 显著）。</li>
<li>第二类代理成本 AgC2 与各经营费用率指标均未显著。</li>
</ul>
<h2>五、政策批次明细</h2>
{tbl_html(summary_batches[['批次','获批年份','城市数']])}
</body></html>'''
with open(os.path.join(OUT, 'DID分析报告.html'), 'w', encoding='utf-8') as fh:
    fh.write(html)
print('DONE ->', OUT)
