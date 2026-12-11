import json
from gpu_counterfactual_expert import buyer_hits, generate_synthetic
from gpu_hard_negative_expert import Extended

def row(chat_id, turns, target):
    return {"chat_id": chat_id, "vertical": "Goods", "payload": json.dumps(turns, ensure_ascii=False), "target": target}

def main():
    train = [row("positive", [{"side": True, "text": "Цена 30000 ₽."}, {"side": False, "text": "Могу предложить 10000 ₽."}], "10000 ₽"), row("pool", [{"side": True, "text": "Отдам за 30000 ₽."}, {"side": False, "text": "Понял."}], "30000 ₽"), row("none", [{"side": True, "text": "Цена 30000 ₽."}, {"side": False, "text": "Пока только уточняю состояние."}], "NONE")]
    gen = Extended(r["target"] for r in train)
    synthetic, manifest = generate_synthetic(train, gen, 1337, 100)
    assert synthetic
    kinds = {r["chat_id"].split("__syn_", 1)[1].rsplit("_", 1)[0] for r in synthetic}
    assert {"reject_high", "insert_offer", "reject_none", "numeric_noise"} <= kinds, kinds
    for r in synthetic:
        hits = {x[3] for x in buyer_hits(json.loads(r["payload"]), gen)}
        if r["target"] != "NONE":
            assert r["target"] in hits, (r["chat_id"], r["target"], hits)
    assert manifest["raw_synthetic_dialogues_saved"] is False
    print("V33_SYNTHETIC_SELFTEST_OK", manifest)

if __name__ == "__main__":
    main()
