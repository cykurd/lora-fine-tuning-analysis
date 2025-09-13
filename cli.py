import argparse
from spam_lora.train import train_main
from spam_lora.evaluate import eval_main
from spam_lora.predict import predict_main


def main():
    parser = argparse.ArgumentParser(description="LoRA fine-tuning CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_train = subparsers.add_parser("train")
    p_train.add_argument("--config", required=True, help="Path to YAML config")

    p_eval = subparsers.add_parser("eval")
    p_eval.add_argument("--config", required=True)
    p_eval.add_argument("--checkpoint", required=True)

    p_pred = subparsers.add_parser("predict")
    p_pred.add_argument("--text", required=True)
    p_pred.add_argument("--checkpoint", required=True)

    args = parser.parse_args()

    if args.command == "train":
        train_main(args.config)
    elif args.command == "eval":
        eval_main(args.config, args.checkpoint)
    elif args.command == "predict":
        predict_main(args.checkpoint, args.text)


if __name__ == "__main__":
    main()
