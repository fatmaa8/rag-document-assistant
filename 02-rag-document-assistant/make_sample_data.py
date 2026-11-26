from pathlib import Path

DOCS = {
    "password_reset": "To reset your password, click 'Forgot password' on the login page and follow the link sent to your email.",
    "refund_policy": "You can return any item within 30 days for a full refund. The item must be unused and in its original packaging.",
    "shipping_times": "Standard shipping takes 3 to 5 business days. Express shipping arrives within 24 hours for an extra fee.",
    "python_venv": "A virtual environment keeps the packages of one Python project separate from others. Create it with python -m venv .venv.",
    "git_commit": "A git commit saves a snapshot of your changes. Use git add to stage files, then git commit -m with a clear message.",
    "docker_basics": "Docker packages an app and its dependencies into a container so it runs the same way on any machine.",
    "pytest_intro": "Pytest finds functions that start with test_ and runs them. A test passes when its assert statements are true.",
    "embeddings": "An embedding turns text into a list of numbers. Texts with similar meaning get vectors that are close together.",
    "vector_database": "A vector database stores embeddings and quickly finds the ones most similar to a query vector.",
    "rag_overview": "Retrieval-augmented generation finds relevant documents first, then gives them to an LLM so it can answer using that context.",
    "sleep_tips": "Go to bed at the same time every day, avoid screens before sleep, and keep your bedroom dark and cool.",
    "healthy_breakfast": "A good breakfast includes protein and fiber, such as eggs with whole grain bread or yogurt with fruit and oats.",
    "study_technique": "Spaced repetition means reviewing material at increasing intervals, which helps you remember it for longer.",
    "saving_money": "Track your spending, set a monthly budget, and move a fixed amount into savings as soon as you get paid.",
    "exercise_routine": "Aim for about 150 minutes of moderate exercise a week, such as brisk walking, plus two strength sessions.",
}

folder = Path("data")
folder.mkdir(exist_ok=True)
for name, text in DOCS.items():
    (folder / f"{name}.txt").write_text(text, encoding="utf-8")
print(f"Wrote {len(DOCS)} files to {folder}/")