# Data Card: Avito buyer-price dialogues

## Source

The data comes from the Stepik lesson [Цена торга](https://stepik.org/lesson/2756239/step/1?unit=2796975). The repository does not redistribute the source archive or dialogue contents.

## Dataset splits

| File | Dialogues | Role |
| --- | ---: | --- |
| train.csv | 19,876 | Training data supplied with the task |
| val.csv | 3,621 | Local evaluation and threshold calibration |
| test.csv | 3,349 | Prediction generation for submission |

Counts refer to the dataset archive used for the documented final run.

## Record structure

The task data stores dialogue messages in a JSON payload. Messages carry a side indicator used to distinguish buyer messages from seller messages. The target is the maximum price proposed or accepted by the buyer, represented as an exact span from a buyer message; otherwise the target is NONE.

## Data handling

- Raw ZIP archives, dialogue CSVs, test predictions, and score dumps are excluded from Git.
- Do not upload private dialogue content, API tokens, credentials, or personal data to issues or pull requests.
- Download the archive from the original Stepik task in an environment where you are permitted to use it.
- Keep local data and generated outputs outside the repository checkout.

## Scope and limitations

This card documents the files and counts used by this project. It does not claim that the source dialogues are anonymized, that the data may be redistributed, or that the project owns the underlying data. Follow the source platform's terms and the competition rules.
