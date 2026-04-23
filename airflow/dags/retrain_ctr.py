"""Scheduled retraining of the news CTR champion/challenger pair.

Flow: refresh data -> train champion -> train challenger (in parallel branches).
Both variants register to MLflow under distinct names and are auto-promoted
to Production by the training job itself.
"""
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator


default_args = {
    "owner": "ml-platform",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}


def _generate_data(**_) -> None:
    from src.training import generate_data
    generate_data.main()


def _train(variant: str, **_) -> None:
    from src.training import train
    train.train_variant(variant)


with DAG(
    dag_id="retrain_news_ctr",
    description="Daily retrain of champion + challenger CTR models",
    default_args=default_args,
    start_date=datetime(2026, 4, 1),
    schedule="0 3 * * *",
    catchup=False,
    max_active_runs=1,
    tags=["ctr", "training", "ab"],
) as dag:
    generate = PythonOperator(
        task_id="generate_data",
        python_callable=_generate_data,
    )

    train_champion = PythonOperator(
        task_id="train_champion",
        python_callable=_train,
        op_kwargs={"variant": "champion"},
    )

    train_challenger = PythonOperator(
        task_id="train_challenger",
        python_callable=_train,
        op_kwargs={"variant": "challenger"},
    )

    generate >> [train_champion, train_challenger]
