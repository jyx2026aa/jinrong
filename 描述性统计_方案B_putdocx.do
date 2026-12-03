*===============================================================
*  方案B（备选） 不装任何外部命令，用 Stata 自带 putdocx 手工画表
*  适用：Stata 15 / 16 / 17 / 18
*  输出：D:\描述性统计表.docx   （三线表格式）
*===============================================================

clear all
set more off

*---------- 第 1 步：打开数据 ----------
use "D:\上市公司 控制变量_剔除金融剔除ST或PT已缩尾.dta", clear

*---------- 第 2 步：登记要统计的变量和它们的中文名字 ----------
* 以后想加变量（比如 ROA、TobinQ），只要在这两行里加，
* 下面所有代码都不用改
local vars  Size Lev
local names "公司规模" "资产负债率"
local k : word count `vars'          // k = 变量个数 = 2

*---------- 第 3 步：逐个变量算统计量，存进矩阵 D ----------
* D 是一个 k 行 6 列的空盒子：
*   第1列 样本量  第2列 平均值  第3列 标准差
*   第4列 最大值  第5列 最小值  第6列 中位数
matrix D = J(`k', 6, .)

local i 1
foreach v of local vars {
    quietly summarize `v', detail     // detail 才会算中位数
    matrix D[`i',1] = r(N)            // 样本量  ：有多少个非缺失值
    matrix D[`i',2] = r(mean)         // 平均值
    matrix D[`i',3] = r(sd)           // 标准差
    matrix D[`i',4] = r(max)          // 最大值
    matrix D[`i',5] = r(min)          // 最小值
    matrix D[`i',6] = r(p50)          // 中位数（50% 分位数）
    local i = `i' + 1
}

*---------- 第 4 步：新建 Word 文档 ----------
putdocx begin

putdocx paragraph, halign(center) spacing(after, 100)
putdocx text ("表1  主要变量描述性统计"), bold

* 建一张空表：(k+1) 行 × 7 列  = 1 行表头 + k 行数据
local lastrow = `k' + 1
putdocx table T = (`lastrow', 7)

*---------- 第 5 步：填表头 ----------
local heads "变量" "样本量" "平均值" "标准差" "最大值" "最小值" "中位数"
local c 1
foreach h of local heads {
    putdocx table T(1,`c') = ("`h'"), halign(center) bold
    local c = `c' + 1
}

*---------- 第 6 步：填数据行 ----------
local r 2
forvalues i = 1/`k' {
    local nm : word `i' of `names'
    putdocx table T(`r',1) = ("`nm'"),                          halign(center)
    putdocx table T(`r',2) = (string(D[`i',1], "%9.0fc")),      halign(center)
    putdocx table T(`r',3) = (string(D[`i',2], "%9.4f")),       halign(center)
    putdocx table T(`r',4) = (string(D[`i',3], "%9.4f")),       halign(center)
    putdocx table T(`r',5) = (string(D[`i',4], "%9.4f")),       halign(center)
    putdocx table T(`r',6) = (string(D[`i',5], "%9.4f")),       halign(center)
    putdocx table T(`r',7) = (string(D[`i',6], "%9.4f")),       halign(center)
    local r = `r' + 1
}

*---------- 第 7 步：美化成论文常用的「三线表」----------
putdocx table T(.,.), border(all, nil) halign(center) font("宋体", 10.5)
putdocx table T(1,.),       border(top, single) border(bottom, single) bold
putdocx table T(`lastrow',.), border(bottom, single)

*---------- 第 8 步：加表注 ----------
putdocx paragraph, spacing(before, 80)
putdocx text ("注：样本为剔除金融业与 ST/PT 公司后的 A 股上市公司；连续变量已缩尾处理。"), font("宋体", 9)

*---------- 第 9 步：保存 ----------
putdocx save "D:\描述性统计表.docx", replace

display _n "===== 搞定！去 D:\描述性统计表.docx 看看 ====="
