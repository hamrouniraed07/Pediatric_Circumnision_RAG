"""
evaluate.py
-----------
Évaluation simple du système RAG.
Teste la pertinence des chunks récupérés et la qualité des réponses.

Usage : python evaluate.py
"""

from rag_pipeline import get_vectorstore, build_rag_chain, ask

# Questions + réponses attendues (mots-clés)
EVAL_SET = [
    {
        "question": "Quelles sont les complications tardives de la circoncision ?",
        "expected_keywords": ["phimosis", "sténose", "adhérence", "foreskin", "redundant"],
        "expected_source": "Late_complications.pdf",
    },
    {
        "question": "Quels sont les risques de l'auto-circoncision ?",
        "expected_keywords": ["nécrose", "infection", "urètre", "saignement", "necrosis"],
        "expected_source": "Complication_following_self-circumcision.pdf",
    },
    {
        "question": "Quelle technique de circoncision pédiatrique est la plus rapide ?",
        "expected_keywords": ["device", "Plastibell", "operative time", "dispositif"],
        "expected_source": "Circumnision_pediatric.pdf",
    },
    {
        "question": "Qu'est-ce que la technique Plastibell ?",
        "expected_keywords": ["Plastibell", "ring", "clamp", "device"],
        "expected_source": "Circumnision_pediatric.pdf",
    },
]


def evaluate_retrieval(vectorstore, eval_set):
    """Évalue si les bons documents sont récupérés pour chaque question."""
    print("\n" + "═" * 60)
    print("📊 ÉVALUATION DU RETRIEVER")
    print("═" * 60)

    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    total, correct = 0, 0

    for item in eval_set:
        docs = retriever.invoke(item["question"])
        retrieved_sources = [d.metadata.get("source_file", "") for d in docs]
        hit = item["expected_source"] in retrieved_sources

        total += 1
        if hit:
            correct += 1

        status = "✅" if hit else "❌"
        print(f"\n{status} Question : {item['question'][:60]}...")
        print(f"   Source attendue  : {item['expected_source']}")
        print(f"   Sources trouvées : {list(set(retrieved_sources))}")

    precision = correct / total * 100
    print(f"\n📈 Précision du retriever : {correct}/{total} = {precision:.0f}%")
    return precision


def evaluate_answers(chain, eval_set):
    """Évalue si les réponses contiennent les mots-clés attendus."""
    print("\n" + "═" * 60)
    print("📊 ÉVALUATION DES RÉPONSES (Keyword Match)")
    print("═" * 60)

    total, correct = 0, 0

    for item in eval_set:
        result = ask(chain, item["question"])
        answer_lower = result["answer"].lower()

        matched = [kw for kw in item["expected_keywords"]
                   if kw.lower() in answer_lower]
        hit = len(matched) >= 1

        total += 1
        if hit:
            correct += 1

        status = "✅" if hit else "❌"
        print(f"\n{status} Question : {item['question'][:60]}...")
        print(f"   Mots-clés attendus : {item['expected_keywords']}")
        print(f"   Mots-clés trouvés  : {matched}")

    accuracy = correct / total * 100
    print(f"\n📈 Précision des réponses : {correct}/{total} = {accuracy:.0f}%")
    return accuracy


if __name__ == "__main__":
    print("\n[INFO] Chargement du système RAG pour évaluation...")
    vectorstore = get_vectorstore()
    chain = build_rag_chain(vectorstore)
    print("[OK] Prêt.\n")

    r_score = evaluate_retrieval(vectorstore, EVAL_SET)
    a_score = evaluate_answers(chain, EVAL_SET)

    print("\n" + "═" * 60)
    print("🏁 RÉSUMÉ FINAL")
    print("─" * 60)
    print(f"   Retriever precision : {r_score:.0f}%")
    print(f"   Answer accuracy     : {a_score:.0f}%")
    print("═" * 60)