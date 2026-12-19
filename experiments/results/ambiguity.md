# 严格计分下的错题分析

只分析复核加重看后未拼对的题。去掉编号与间隔，保留完整的凹凸边缘、背景与 RGB 像素，逐块比较预测位置的碎片与标准碎片。两块的像素完全相同时，交换身份仍会被严格指标判错。所有原分数照常保留。

| 清单 | 尺寸 | 已跑 | 严格错题 | 非完整有效解 | 所有错位均为相同像素互换 |
|---|---|---:|---:|---:|---:|
| 另留验证 | 4×4 | 94 | 0 | 0 | 0 |
| 另留验证 | 8×8 | 94 | 0 | 0 | 0 |
| 另留验证 | 16×16 | 94 | 11 | 0 | 0 |
| 固定训练 | 4×4 | 500 | 0 | 0 | 0 |
| 固定训练 | 8×8 | 500 | 11 | 0 | 2 |
| 固定训练 | 16×16 | 204 | 13 | 4 | 0 |
| 开发验证 | 4×4 | 60 | 0 | 0 | 0 |
| 开发验证 | 8×8 | 60 | 2 | 0 | 0 |
| 开发验证 | 16×16 | 60 | 3 | 2 | 0 |

裁剪按 JigShape 当前版式，每个方格去掉四边各 6 像素的留白与编号区域。按原始像素的 SHA-256 判断相同，未放宽颜色或形状阈值。这项分析使用答案，只在求解结束后运行。

| 清单 | 尺寸 | 来源 | 错位数 | 其中像素相同 | 仅像素相同互换 |
|---|---|---|---:|---:|---|
| 另留验证 | 16×16 | `Unsplash_8se07e4kIDk` | 92 | 0 | 否 |
| 另留验证 | 16×16 | `Unsplash_ZX8W_cVMYYM` | 30 | 0 | 否 |
| 另留验证 | 16×16 | `Unsplash_b7rnUVRvWtU` | 9 | 0 | 否 |
| 另留验证 | 16×16 | `Unsplash_ebRanmiyixs` | 11 | 0 | 否 |
| 另留验证 | 16×16 | `Unsplash_jl2T_E4tUyo` | 3 | 0 | 否 |
| 另留验证 | 16×16 | `Unsplash_ljoFhMwov8U` | 41 | 1 | 否 |
| 另留验证 | 16×16 | `Unsplash_nZKNG8ZW2Gw` | 19 | 2 | 否 |
| 另留验证 | 16×16 | `Unsplash_wk3VvqvVwRU` | 24 | 0 | 否 |
| 另留验证 | 16×16 | `Unsplash_xuN4ZvsiamU` | 2 | 0 | 否 |
| 另留验证 | 16×16 | `Unsplash_yqymOwXGZ1Y` | 18 | 4 | 否 |
| 另留验证 | 16×16 | `Unsplash_z2gSHd515EY` | 3 | 0 | 否 |
| 固定训练 | 8×8 | `Unsplash_0UXP93NNS1s` | 4 | 0 | 否 |
| 固定训练 | 8×8 | `Unsplash_4i6Fsw5kl5M` | 19 | 12 | 否 |
| 固定训练 | 8×8 | `Unsplash_BnoPHOgbf9M` | 2 | 0 | 否 |
| 固定训练 | 8×8 | `Unsplash_DbTK5qgxo9U` | 2 | 0 | 否 |
| 固定训练 | 8×8 | `Unsplash_EWpsHYyDL34` | 6 | 2 | 否 |
| 固定训练 | 8×8 | `Unsplash_Ji8-hGno4rA` | 15 | 8 | 否 |
| 固定训练 | 8×8 | `Unsplash_LT65hL9fcP4` | 2 | 0 | 否 |
| 固定训练 | 8×8 | `Unsplash_PiMbYtSdoyc` | 11 | 2 | 否 |
| 固定训练 | 8×8 | `Unsplash_QuVlLdpiwwA` | 7 | 7 | 是 |
| 固定训练 | 8×8 | `Unsplash_gULJzSnDuZU` | 2 | 0 | 否 |
| 固定训练 | 8×8 | `Unsplash_xCpB1A5vrFk` | 4 | 4 | 是 |
| 固定训练 | 16×16 | `DIV8K_0128` | 2 | 0 | 否 |
| 固定训练 | 16×16 | `Unsplash_-MCE3RoQz3U` | 255 | 0 | 否 |
| 固定训练 | 16×16 | `Unsplash_-uzgaA9LfNw` | 4 | 0 | 否 |
| 固定训练 | 16×16 | `Unsplash_0UXP93NNS1s` | 18 | 0 | 否 |
| 固定训练 | 16×16 | `Unsplash_4Lh-4xE5_Js` | 16 | 4 | 否 |
| 固定训练 | 16×16 | `Unsplash_4i6Fsw5kl5M` | 250 | 5 | 否 |
| 固定训练 | 16×16 | `Unsplash_DbTK5qgxo9U` | 203 | 3 | 否 |
| 固定训练 | 16×16 | `Unsplash_EWpsHYyDL34` | 51 | 3 | 否 |
| 固定训练 | 16×16 | `Unsplash_F1rES0sVuIw` | 47 | 0 | 否 |
| 固定训练 | 16×16 | `Unsplash_HVGn7_dMNX0` | 4 | 0 | 否 |
| 固定训练 | 16×16 | `Unsplash_JVd2FchPjCg` | 2 | 0 | 否 |
| 固定训练 | 16×16 | `Unsplash_JZyy7aUeSiw` | 5 | 0 | 否 |
| 固定训练 | 16×16 | `Unsplash_Ji8-hGno4rA` | 109 | 8 | 否 |
| 开发验证 | 8×8 | `Unsplash_H3z8BDFIByU` | 26 | 2 | 否 |
| 开发验证 | 8×8 | `Unsplash_kjE7bvuLB44` | 13 | 0 | 否 |
| 开发验证 | 16×16 | `Unsplash_H3z8BDFIByU` | 249 | 12 | 否 |
| 开发验证 | 16×16 | `Unsplash_PgSxHidgJHQ` | 33 | 2 | 否 |
| 开发验证 | 16×16 | `Unsplash_kjE7bvuLB44` | 255 | 4 | 否 |
