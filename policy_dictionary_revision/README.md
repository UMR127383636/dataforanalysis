# 主题词典修订候选（开发样本）

仅使用70条开发样本的模型辅助语义编码。原始246词主题词典不改动；候选删除58词、新增66词，共254词；分词保护词由254增至324。修订思路为减少宽泛词、补充较明确的专业表达、保护部门名称和电商服务复合词。部分新词仍依赖语境，如农村环境监测、数据审核；最长匹配也会使嵌套的短词不再命中。必须用独立验证样本检验，不能以开发集提升作为最终准确率。部分参考标签使用相邻原文解释，单句关键词可能无法复现；标注是模型辅助编码，非独立人工金标准。原始标签不改动。

`dev_icu_diagnostic.csv` 和 `dev_icu_details.csv` 为当前环境真实ICU试验，仅作诊断；正式Jieba比较请使用原仓库的冻结样本。未使用验证集作词典修改。

## Windows
将本目录放在仓库根目录，与 `policy_final_validation` 同级。将 `dev_A_model_assisted.csv` 放入 `validation_runs/baseline/annotation`，不覆盖原人工标注模板。保持现有虚拟环境，执行：

```powershell
cd D:\digital_village_validation
& 'D:\FOUNDRYY\.venv\Scripts\python.exe' policy_dictionary_revision/compare_dev.py --labels validation_runs/baseline/annotation/dev_A_model_assisted.csv
```

程序检查原始59份文本哈希、冻结词典和配置哈希、70条原文及原始预测一致性；对照修订候选。输出 `validation_runs/dev_dictionary_comparison`，不修改原始分词和样本，不读取或输出独立验证集预测。提交 `dev_metrics.csv`、`dev_errors.csv`、`evaluation_info.json`。不要将结果称为人工准确率。脚本在当前环境通过语法检查与ICU替代诊断，正式Jieba入口需在Windows执行。若原始预测不一致，程序停止并报出ID。

先检查实际Jieba开发结果，再冻结候选词典，完成独立验证。验证后重新运行全语料分析与图表生成，不要提前把候选结果作为最终论文结论。
