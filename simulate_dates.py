from datetime import date, timedelta

from date_logic import classify_expiry
from llm_advisor import generate_advice


def main():
    today = date.today()
    scenarios = [
        ("Poulet", today + timedelta(days=7)),
        ("Yaourt", today + timedelta(days=2)),
        ("Poisson", today - timedelta(days=1)),
    ]

    for product, dlc in scenarios:
        result = classify_expiry(dlc, today=today)
        print("\n========================")
        print(f"Produit: {product}")
        print(f"Aujourd'hui: {today.isoformat()}")
        print(f"DLC: {dlc.isoformat()}")
        print(f"Statut: {result.status}")
        print(result.message)
        advice = generate_advice(product, result.status, dlc, today)
        print(f"Conseil: {advice}")


if __name__ == "__main__":
    main()

