"""
main.py
-------
Interface en ligne de commande pour le RAG Circoncision Pédiatrique.

Usage :
    python main.py                    → Mode interactif (chat)
    python main.py --rebuild          → Reconstruit l'index FAISS
    python main.py --demo             → Lance les questions de démonstration
"""

import argparse
import sys
from rag_pipeline import get_vectorstore, build_rag_chain, ask, display_result

# ─────────────────────────────────────────
# Questions de démonstration
# ─────────────────────────────────────────
DEMO_QUESTIONS = [
    "Quelles sont les complications les plus fréquentes après une circoncision pédiatrique ?",
    "Quelle est la différence entre la technique conventionnelle et la technique assistée par dispositif ?",
    "Quelles complications peuvent survenir lors d'une auto-circoncision ?",
    "Qu'est-ce que la sténose méatale et comment est-elle traitée ?",
    "Quels sont les avantages de la technique Plastibell par rapport à la chirurgie classique ?",
]


# ─────────────────────────────────────────
# Mode interactif
# ─────────────────────────────────────────
def interactive_mode(chain):
    print("\n" + "╔" + "═" * 58 + "╗")
    print("║     🏥 RAG CIRCONCISION PÉDIATRIQUE — Mode Chat         ║")
    print("║     Basé sur 3 articles médicaux scientifiques          ║")
    print("║     Tapez 'quit' ou 'exit' pour quitter                 ║")
    print("╚" + "═" * 58 + "╝\n")

    while True:
        try:
            question = input("❓ Votre question : ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[INFO] Session terminée.")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("[INFO] Au revoir !")
            break

        print("\n[...] Recherche en cours dans les documents...")
        result = ask(chain, question)
        display_result(result)


# ─────────────────────────────────────────
# Mode démonstration
# ─────────────────────────────────────────
def demo_mode(chain):
    print("\n" + "╔" + "═" * 58 + "╗")
    print("║     🏥 RAG CIRCONCISION PÉDIATRIQUE — Démo              ║")
    print("╚" + "═" * 58 + "╝\n")

    for i, question in enumerate(DEMO_QUESTIONS, 1):
        print(f"\n🔹 Question {i}/{len(DEMO_QUESTIONS)} : {question}")
        result = ask(chain, question)
        display_result(result)

        if i < len(DEMO_QUESTIONS):
            input("   [Appuyez sur Entrée pour la question suivante...]\n")


# ─────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="RAG sur les PDFs de circoncision pédiatrique"
    )
    parser.add_argument("--rebuild", action="store_true",
                        help="Reconstruit l'index FAISS depuis les PDFs")
    parser.add_argument("--demo",    action="store_true",
                        help="Lance les questions de démonstration")
    parser.add_argument("--question", type=str,
                        help="Pose une question unique et quitte")
    args = parser.parse_args()

    print("\n[INFO] Chargement du vectorstore...")
    vectorstore = get_vectorstore(force_rebuild=args.rebuild)

    print("[INFO] Construction de la chaîne RAG...")
    chain = build_rag_chain(vectorstore)
    print("[OK] Système RAG prêt !\n")

    if args.question:
        result = ask(chain, args.question)
        display_result(result)

    elif args.demo:
        demo_mode(chain)

    else:
        interactive_mode(chain)


if __name__ == "__main__":
    main()