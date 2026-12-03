*===============================================================
*  方案A（推荐） 用 sum2docx 一步生成 Word 描述性统计表
*  适用：Stata 13 及以上   需联网安装一次外部命令
*  输出：D:\描述性统计表.docx
*===============================================================

clear all
set more off

*---------- 第 0 步：安装外部命令（只需做一次） ----------
* 把下一行最前面的 * 删掉，选中后 Ctrl+D 运行，装好后重新注释掉即可
* ssc install sum2docx, replace


*---------- 第 1 步：打开数据 ----------
use "D:\上市公司 控制变量_剔除金融剔除ST或PT已缩尾.dta", clear

* 先偷看一眼数据长什么样（不想看可以删掉这两行）
describe Size Lev
summarize Size Lev


*---------- 第 2 步：给变量贴上中文名称 ----------
* 这一步决定了 Word 表格第一列显示什么文字
label variable Size "公司规模"
label variable Lev  "资产负债率"


*---------- 第 3 步：一键出表 ----------
sum2docx Size Lev using "D:\描述性统计表.docx", replace        ///
    stats(N mean(%9.4f) sd(%9.4f) max(%9.4f) min(%9.4f) median(%9.4f))  ///
    title("表1  主要变量描述性统计")                            ///
    note("注：样本为剔除金融业与 ST/PT 公司后的 A 股上市公司；连续变量已缩尾处理。")

display _n "===== 搞定！去 D:\描述性统计表.docx 看看 ====="
