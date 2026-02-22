import argparse
from datetime import date
from pathlib import Path

import cv2
from dotenv import load_dotenv

from date_logic import classify_expiry
from llm_advisor import generate_advice
from ocr_pipeline import extract_text_and_expiry

load_dotenv()
DATASET_CANDIDATES = [
    Path("food images"),
    Path("food_images"),
    Path("Food Images"),
    Path("dataset"),
    Path("images"),
]


def process_frame(image, product_name: str, engine: str, prefer_gpu: bool):
    result = extract_text_and_expiry(image, engine=engine, prefer_gpu=prefer_gpu)

    print("\n=== OCR RESULT ===")
    print(result["full_text"] if result["full_text"] else "(aucun texte detecte)")

    expiry_iso = result["expiry_date"]
    if not expiry_iso:
        print("DLC non detectee.")
        if result["text_lines"]:
            print("Texte OCR detecte (debug):")
            for line in result["text_lines"][:12]:
                print(f"- {line}")
        return

    expiry_date = date.fromisoformat(expiry_iso)
    classification = classify_expiry(expiry_date)

    print("\n=== CLASSIFICATION ===")
    print(f"Produit: {product_name}")
    print(f"DLC: {expiry_date.isoformat()}")
    print(f"Statut: {classification.status}")
    print(f"Jours avant expiration: {classification.days_to_expiry}")
    print(classification.message)

    if classification.status in {"ALERTE_GASPILLAGE", "PERIME_ANOMALIE"}:
        advice = generate_advice(
            product_name=product_name,
            status=classification.status,
            expiry_date=expiry_date,
            today=date.today(),
        )
        print("\n=== CONSEIL LLM ===")
        print(advice)


def run_image_mode(image_path: str, product_name: str, engine: str, prefer_gpu: bool):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Impossible de lire l'image: {image_path}")
    process_frame(image, product_name, engine, prefer_gpu)


def run_camera_mode(product_name: str, engine: str, camera_index: int, prefer_gpu: bool):
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(
            f"Impossible d'ouvrir la camera index={camera_index}. "
            "Verifiez les permissions Windows et l'index."
        )

    print("Camera active. Touches: [s]=scanner frame, [q]=quitter")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Lecture camera echouee.")
            break

        cv2.imshow("IoT Scanner - Press s to scan / q to quit", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        if key == ord("s"):
            process_frame(frame, product_name, engine, prefer_gpu)

    cap.release()
    cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Systeme IoT anti-gaspillage avec OCR + logique DLC + assistant LLM."
    )
    parser.add_argument(
        "--product",
        default="Produit inconnu",
        help="Nom du produit pour le conseil LLM.",
    )
    parser.add_argument(
        "--engine",
        choices=["easyocr", "tesseract"],
        default="easyocr",
        help="Moteur OCR.",
    )
    parser.add_argument(
        "--image",
        default=None,
        help="Chemin image direct. Si absent, mode interactif (dataset ou camera).",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Index de camera Windows (defaut=0).",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force OCR sur CPU (desactive GPU).",
    )
    return parser.parse_args()


def ask_source_choice() -> str:
    while True:
        choice = input("Source image: dataset (d) ou camera (c) ? ").strip().lower()
        if choice in {"d", "c"}:
            return choice
        print("Choix invalide. Tapez 'd' pour dataset ou 'c' pour camera.")


def ask_dataset_image_path() -> str:
    dataset_dir = None
    for candidate in DATASET_CANDIDATES:
        if candidate.exists() and candidate.is_dir():
            dataset_dir = candidate
            break

    while dataset_dir is None:
        entered = input(
            "Dossier dataset introuvable. Entrez le chemin du dossier images: "
        ).strip().strip('"')
        if not entered:
            print("Chemin vide. Reessayez.")
            continue
        candidate = Path(entered)
        if candidate.exists() and candidate.is_dir():
            dataset_dir = candidate
            break
        print(f"Dossier invalide: {candidate}")

    while True:
        image_name = input(
            f"Entrez le nom de l'image dans '{dataset_dir}' (ex: 1.jpeg): "
        ).strip()
        if not image_name:
            print("Nom vide. Reessayez.")
            continue

        image_path = dataset_dir / image_name
        if image_path.exists() and image_path.is_file():
            return str(image_path)

        print(f"Image introuvable: {image_path}")


def main():
    args = parse_args()
    prefer_gpu = not args.cpu

    if args.image:
        run_image_mode(args.image, args.product, args.engine, prefer_gpu)
        return

    choice = ask_source_choice()
    if choice == "d":
        dataset_image_path = ask_dataset_image_path()
        run_image_mode(dataset_image_path, args.product, args.engine, prefer_gpu)
        return

    run_camera_mode(args.product, args.engine, args.camera_index, prefer_gpu)


if __name__ == "__main__":
    main()
