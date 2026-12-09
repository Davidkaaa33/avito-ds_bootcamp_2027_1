# Hybrid v8 — experimental

Main remains at v6 (Stepik Macro-F1 0.90214). V8 local exploratory val Macro-F1: 0.9040002089552966 versus v6 0.9021246263469453. Goods 0.9428571429, Transport 0.9471598415, Realty 0.9096573209, Services 0.8163265306. Review of 65 additional dialogs per split changed 8 val and 4 test predictions. V7 rejected: 0.8927798358 after excluding third-party quotes. A structured service-budget rule had 36/39 exact matches for upper bound, 3/3 for lower bound on train; did not meet preselected support >=20 and accuracy >=95%, not applied.

Exact-span candidate oracle on val: macro-F1 0.9922291755. Seven positive targets do not occur literally in side=false messages, so a strict exact-substring solution cannot reach 1 on this split. The oracle uses gold and is diagnostic only.

V8 test file: answer_hybrid_v8.csv, 3349 rows, SHA-256 ad5f9e457cc9f2e7a31768401e2de6ecc7bff0c13845525920067b76fdb3cba1. Test labels and Stepik score unknown. Local metric uses repeatedly inspected val; manual review is not an automated inference benchmark. No raw dialogs or test predictions committed.
