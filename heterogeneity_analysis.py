# -*- coding: utf-8 -*-
"""异质性分析：产权、区域、管制行业、企业规模、企业年龄"""
import os, re, base64
import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS

DESKTOP = r'C:/Users/Lenovo/Desktop'
TXT = os.path.join(DESKTOP, '第一批.txt')
DTA = os.path.join(DESKTOP, '上市公司 控制变量_剔除金融剔除ST或PT已缩尾.dta')
OUT = r'C:/Users/Lenovo/WorkBuddy/2026-11-28-01-24-40/output'
os.makedirs(OUT, exist_ok=True)

# ---------- 解析政策批次 ----------
lines = [l.strip() for l in open(TXT, encoding='utf-8').read().splitlines() if l.strip()]
SUF = ('市', '地区', '自治州', '新区', '全岛')
city_year = {}
for i, l in enumerate(lines):
    if re.match(r'^第[一二三四五六七八九十]+批$', l) and i + 1 < len(lines):
        desc = re.sub(r'\[[^\]]*\]', '', lines[i + 1])
        yr = int(re.search(r'(\d{4})年', desc).group(1))
        cities = [re.search(r'（([\u4e00-\u9fa5]+)）', desc).group(1)] if yr == 2015 else [
            c.strip() for c in re.search(r'在(.+?)(?:这\d+个城市|等\d+个城市)', desc)
            .group(1).replace('海南全岛和', '海南全岛、').split('、')]
        for c in cities:
            if c == '海南全岛':
                continue
            city_year[c if c.endswith(SUF) else c + '市'] = min(
                city_year.get(c if c.endswith(SUF) else c + '市', 9999), yr)

df = pd.read_stata(DTA, convert_categoricals=False)
df['pilot_year'] = df['所属城市'].map(city_year)
df['Treat'] = df['pilot_year'].notna().astype(int)
df['Post'] = (df['Treat'].eq(1) & df['year'].ge(df['pilot_year'])).astype(int)
df['DID'] = df['Treat'] * df['Post']
df['lnEmploy'] = np.log(df['Employ'])

OUTCOMES = ['AgC1_1', 'AgC1_2', 'AgC1_3', 'AgC2', 'lnEmploy', 'Cap1', 'Cap2', 'Pay']
NAMES = {'AgC1_1': '第一类代理成本-管理费用率', 'AgC1_2': '第一类代理成本-经营费用率',
         'AgC1_3': '第一类代理成本-总资产周转率', 'AgC2': '第二类代理成本',
         'lnEmploy': '员工人数（对数）', 'Cap1': '资本密集度', 'Cap2': '资产/营业收入',
         'Pay': '薪酬（对数）'}
CONTROLS = ['Size', 'Lev', 'ROA', 'ROE', 'Cashflow', 'INV', 'FIXED', 'Growth', 'Loss',
            'Board', 'Indep', 'Dual', 'Top1', 'Top5', 'Top10', 'Balance1', 'Balance2',
            'TobinQ', 'SOE', 'ListAge', 'FirmAge', 'INST', 'Mshare', 'Big4']

panel = df.set_index(['stkcd', 'year']).sort_index()

# ---------- 分组变量 ----------
# 规模/年龄按企业样本期均值分组，保证分组在企业内稳定
size_firm = panel.groupby(level=0)['Size'].mean()
age_firm = panel.groupby(level=0)['FirmAge'].mean()
size_med, age_med = size_firm.median(), age_firm.median()
panel['g_size'] = (panel.index.get_level_values(0).map(size_firm) > size_med).astype(int)
panel['g_age'] = (panel.index.get_level_values(0).map(age_firm) > age_med).astype(int)

DIMS = {
    '产权性质': {'col': 'SOE', 'labels': {0: '民营', 1: '国企'}, 'base': 0},
    '企业区域': {'col': '企业区域', 'labels': {2: '东部', 1: '中部', 0: '西部'}, 'base': 2},
    '管制行业': {'col': '管制行业', 'labels': {0: '非管制', 1: '管制'}, 'base': 0},
    '企业规模': {'col': 'g_size', 'labels': {0: '小规模', 1: '大规模'}, 'base': 0},
    '企业年龄': {'col': 'g_age', 'labels': {0: '年轻', 1: '年长'}, 'base': 0},
}

def stars(p):
    return '***' if p < .01 else ('**' if p < .05 else ('*' if p < .1 else ''))

def fit(y, d, rhs):
    d2 = d[[y] + rhs].dropna()
    formula = f'{y} ~ ' + ' + '.join(rhs) + ' + EntityEffects + TimeEffects'
    mod = PanelOLS.from_formula(formula, data=d2, drop_absorbed=True, check_rank=False)
    return mod.fit(cov_type='clustered', cluster_entity=True)

from scipy import stats

rows, forest, dim_summary = [], [], []
for dim, cfg in DIMS.items():
    gcol, labels = cfg['col'], cfg['labels']
    for y in OUTCOMES:
        coefs, ses = {}, {}
        for g, lab in labels.items():
            d = panel[panel[gcol].eq(g)]
            if len(d) < 100:
                continue
            r = fit(y, d, ['DID'] + CONTROLS)
            coefs[lab] = r.params['DID']
            ses[lab] = float(r.std_errors['DID'])
            rows.append({'维度': dim, '分组': lab, '因变量': NAMES[y], '变量': y,
                         'DID系数': round(r.params['DID'], 5), 't值': round(r.tstats['DID'], 3),
                         'p值': round(r.pvalues['DID'], 5), '显著性': stars(r.pvalues['DID']),
                         '观测值': int(r.nobs), '组间差异p值': None})
            forest.append({'维度': dim, '分组': lab, '因变量': y, '系数': r.params['DID'],
                           '标准误': ses[lab]})
        # 独立样本系数差异检验（各分组回归独立估计年份效应，避免合并回归强制共同年份效应的偏误）
        labs = list(coefs)
        b = np.array([coefs[l] for l in labs]); se = np.array([ses[l] for l in labs])
        if len(labs) == 2:
            z = abs(b[0] - b[1]) / np.sqrt(se[0] ** 2 + se[1] ** 2)
            diff_p = 2 * (1 - stats.norm.cdf(z))
            diff_coef = b[0] - b[1]
        else:
            w = 1 / se ** 2
            bbar = np.sum(w * b) / np.sum(w)
            q = np.sum((b - bbar) ** 2 / se ** 2)
            diff_p = 1 - stats.chi2.cdf(q, df=len(labs) - 1)
            diff_coef = np.nan
        for row in rows:
            if row['维度'] == dim and row['变量'] == y:
                row['组间差异p值'] = round(float(diff_p), 5)
        dim_summary.append({'维度': dim, '因变量': NAMES[y], '组间差异p值': float(diff_p),
                            '系数差': diff_coef if len(labs) == 2 else np.nan})

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, '异质性分析结果.csv'), index=False, encoding='utf-8-sig')
pd.DataFrame(dim_summary).to_csv(os.path.join(OUT, '异质性组间差异检验.csv'), index=False, encoding='utf-8-sig')
pd.DataFrame(forest).to_csv(os.path.join(OUT, '异质性森林图数据.csv'), index=False, encoding='utf-8-sig')
print(res.groupby('维度')['DID系数'].count().to_string())
print('rows:', len(res))

# ---------- 森林图（主因变量 AgC1_1） ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
f = pd.DataFrame(forest)
f = f[f['因变量'] == 'AgC1_1'].copy()
ylabels = [f'{r.维度}·{r.分组}' for r in f.itertuples(index=False)]
fig, ax = plt.subplots(figsize=(9, 5.8), dpi=160)
for i, r in enumerate(f.itertuples(index=False)):
    lo, hi = r.系数 - 1.96 * r.标准误, r.系数 + 1.96 * r.标准误
    ax.plot([lo, hi], [i, i], color='#1f618d' if r.系数 > 0 else '#c0392b', lw=2)
    ax.plot(r.系数, i, 'o', color='#1f618d' if r.系数 > 0 else '#c0392b', ms=7)
ax.axvline(0, color='#7f8c8d', ls='--', lw=1)
ax.set_yticks(range(len(f))); ax.set_yticklabels(ylabels, fontsize=10)
ax.invert_yaxis()
ax.set_xlabel('DID 系数（95% 置信区间）', fontsize=11)
ax.set_title('异质性分析森林图（因变量：第一类代理成本 AgC1_1）', fontsize=13, fontweight='bold')
ax.grid(axis='x', alpha=0.25)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
fig.tight_layout()
png = os.path.join(OUT, '异质性森林图.png')
fig.savefig(png, bbox_inches='tight'); plt.close(fig)
with open(png, 'rb') as fh:
    png_b64 = base64.b64encode(fh.read()).decode()

# ---------- HTML 报告 ----------
def tbl_html(d):
    th = ''.join(f'<th>{c}</th>' for c in d.columns)
    tr = ''.join('<tr>' + ''.join(f'<td>{v}</td>' for v in row) + '</tr>' for row in d.astype(str).values)
    return f'<table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>'

blocks = []
for dim, cfg in DIMS.items():
    sub = res[res['维度'] == dim].copy()
    piv = sub.pivot(index='因变量', columns='分组', values='DID系数')
    piv = piv[[l for l in cfg['labels'].values() if l in piv.columns]]
    pval = sub.groupby('因变量')['组间差异p值'].first()
    piv['组间差异p值'] = piv.index.map(pval)
    piv = piv.reset_index()
    for c in piv.columns[1:-1]:
        piv[c] = piv[c].map(lambda v: f'{v:+.4f}')
    piv['组间差异p值'] = piv['组间差异p值'].map(lambda v: f'{v:.4f}')
    blocks.append(f'<h2>{dim}</h2>' + tbl_html(piv))

html = f'''<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>异质性分析结果</title><style>
body{{font-family:"Microsoft YaHei","PingFang SC",sans-serif;color:#2c3e50;max-width:1080px;margin:32px auto;padding:0 24px;line-height:1.65;background:#fff}}
h1{{font-size:23px;border-bottom:3px solid #2980b9;padding-bottom:10px}}
h2{{font-size:17px;color:#1f618d;margin-top:30px}}
table{{border-collapse:collapse;width:100%;margin:12px 0;font-size:13px}}
th,td{{border:1px solid #d5dbdb;padding:7px 9px;text-align:center}}
th{{background:#eaf2f8}} tr:nth-child(even){{background:#f8fbfd}}
.note{{background:#fdfefe;border-left:4px solid #2980b9;padding:10px 16px;color:#566573;font-size:13px}}
img{{max-width:100%;display:block;margin:14px auto}}
</style></head><body>
<h1>跨境电商综合试验区设立的异质性分析</h1>
<p>在基准回归（企业+年份双向固定效应、控制变量、标准误按企业聚类）基础上，按 <b>产权性质、企业区域、管制行业、企业规模、企业年龄</b> 五个维度进行分组回归；规模与年龄按企业样本期均值分组以保证组间稳定。表中为各组的 DID 系数，最后一列为独立样本系数差异检验的 p 值（两组用 z 检验，三组区域用卡方联合检验）。该检验直接比较分组回归系数，避免合并回归强制共同年份固定效应带来的偏误。</p>
{''.join(blocks)}
<h2>森林图（AgC1_1）</h2>
<img src="data:image/png;base64,{png_b64}" alt="异质性森林图">
<div class="note">注：完整 t 值、p 值与各分组观测值见“异质性分析结果.csv”；分组系数差与检验 p 值见“异质性组间差异检验.csv”。</div>
</body></html>'''
with open(os.path.join(OUT, '异质性分析报告.html'), 'w', encoding='utf-8') as fh:
    fh.write(html)
print('DONE ->', OUT)
