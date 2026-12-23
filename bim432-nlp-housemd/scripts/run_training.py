"""Tek komutla tüm modelleri eğit."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_loader import prepare_and_save
from src.models.classical import train_all as train_classical
from src.models.ner import train_and_evaluate as train_ner
from src.chatbot.house_bot import HouseBot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-data", action="store_true", help="Veri ön işlemeyi atla")
    parser.add_argument("--skip-bert", action="store_true", help="BERT eğitimini atla")
    parser.add_argument("--bert-epochs", type=int, default=None)
    parser.add_argument("--task", type=str, default=None,
                        help="Tek görev (ör. sarcasm). Boş bırakılırsa tümü.")
    args = parser.parse_args()

    if not args.skip_data:
        print(">>> Veri hazırlığı...")
        train, val, test = prepare_and_save()
        print(f"   train={len(train)}  val={len(val)}  test={len(test)}")

    print("\n>>> Klasik ML modelleri...")
    summary_cls = train_classical([args.task] if args.task else None)
    print(summary_cls.to_string(index=False))

    print("\n>>> NER (sözlük tabanlı)...")
    train_ner()

    print("\n>>> House chatbot hazırlanıyor...")
    bot = HouseBot()
    bot.save()

    if not args.skip_bert:
        print("\n>>> BERT fine-tuning...")
        from src.models.bert_trainer import train_all as train_bert
        tasks = [args.task] if args.task else None
        summary_bert = train_bert(tasks=tasks, epochs=args.bert_epochs)
        print(summary_bert.to_string(index=False))

    print("\n[+] Tüm eğitim tamamlandı.")


if __name__ == "__main__":
    main()
