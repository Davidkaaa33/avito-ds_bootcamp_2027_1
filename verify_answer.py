import argparse
import csv
import json
import zipfile
from pathlib import Path

from span_coverage import load_split


def read_test(archive, test_csv):
    if archive:
        with zipfile.ZipFile(archive) as source:
            try:
                return load_split(source, "test")
            except StopIteration:
                raise ValueError("test.csv was not found in the archive") from None
    with test_csv.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def verify(answer_path, test_rows):
    messages_by_id = {}
    for row in test_rows:
        chat_id = row["chat_id"]
        if chat_id in messages_by_id:
            raise ValueError("Duplicate chat_id in test.csv")
        messages_by_id[chat_id] = [
            message["text"] for message in json.loads(row["payload"]) if not message["side"]
        ]

    seen = set()
    price_count = 0
    with answer_path.open(encoding="utf-8", newline="") as source:
        reader = csv.reader(source, strict=True)
        if next(reader, None) != ["chat_id", "target_price"]:
            raise ValueError("Expected header chat_id,target_price")
        for record_number, row in enumerate(reader, start=2):
            if len(row) != 2:
                raise ValueError(f"Record {record_number} must contain exactly two fields")
            chat_id, price = row
            if chat_id not in messages_by_id:
                raise ValueError(f"Record {record_number} has a chat_id absent from test.csv")
            if chat_id in seen:
                raise ValueError(f"Record {record_number} repeats a chat_id")
            if not price or price != price.strip():
                raise ValueError(f"Record {record_number} has an empty or untrimmed target_price")
            if price != "NONE":
                if not any(price in text for text in messages_by_id[chat_id]):
                    raise ValueError(f"Record {record_number} has no matching span in a buyer message")
                price_count += 1
            seen.add(chat_id)

    missing = len(messages_by_id) - len(seen)
    if missing:
        raise ValueError(f"Missing predictions for {missing} test chats")
    return len(seen), price_count


def main():
    parser = argparse.ArgumentParser(description="Verify the format and price spans of a Stepik answer")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--test-csv", type=Path)
    parser.add_argument("--answer", type=Path, default=Path("answer.csv"))
    args = parser.parse_args()
    try:
        count, prices = verify(args.answer, read_test(args.archive, args.test_csv))
    except (OSError, ValueError, KeyError, csv.Error, zipfile.BadZipFile) as error:
        parser.exit(1, f"Verification failed: {error}\n")
    print(f"Verified {count} predictions ({prices} prices, {count - prices} NONE).")


if __name__ == "__main__":
    main()
