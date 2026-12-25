"""Run PrismaDV on the fraud pipeline. Run with: uv run --project <PrismaDV folder> python run_fraud.py"""
import sys
from pathlib import Path

import oyaml as yaml
import pandas as pd
from dotenv import load_dotenv

HERE = Path(__file__).parent
REPO = HERE / "PrismaDV"
load_dotenv(REPO / ".env")

from prismadv.dq_manager import DeequDataQualityManager
from prismadv.inspector.deequ.deequ_inspector_manager import DeequInspectorManager
from prismadv.llm.langchain.models.prismadv import PrismaLangChainDV
from prismadv.loader import FileLoader

MODEL = sys.argv[1] if len(sys.argv) > 1 else "gemini-2.5-flash"

sample = pd.read_csv(HERE / "sample.csv")  # 2,000 genuine + 50 fraud rows from the training period

manager = DeequDataQualityManager()
spark_df, spark = manager.spark_df_from_pandas_df(sample)
columns = DeequInspectorManager().spark_df_to_column_desc_dict(spark, spark_df)
code, _ = FileLoader.load_py_file(HERE / "fraud_pipeline.py").extract_assertions()

model = PrismaLangChainDV(
    model_name=MODEL,
    downstream_task_description="Train a classifier that detects fraudulent card transactions.",
)
constraints, _, cost = model.invoke({
    "code_script": code,
    "column_desc_dict": columns,
    "columns_desc": yaml.dump(columns, sort_keys=False),
    "cfg_use_dataflow": True,
    "spark": spark,
    "data_sample": spark_df,
})

result = {"model": MODEL, "constraints": constraints.to_dict()["constraints"], "cost_summary": cost}
(HERE / "constraints.yaml").write_text(yaml.dump(result, sort_keys=False), encoding="utf-8")
print(yaml.dump(result, sort_keys=False))
spark.stop()
