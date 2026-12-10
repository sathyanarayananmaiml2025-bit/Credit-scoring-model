# GitHub Upload Instructions

## One-time setup
1. Create a free account at https://github.com
2. Tell Git who you are:
```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

## Create the repository
1. On GitHub click **+ > New repository**.
2. Name: `credit-scoring-model`. Description: "Credit scoring with Logistic Regression, Decision Tree and Random Forest + Streamlit app".
3. Choose **Public**. Do **not** tick "Add a README" (you already have one). Click **Create repository**.

## Push your code
Run these inside the project folder (VS Code terminal):
```bash
git init
git add .
git commit -m "Initial commit: Credit Scoring Model with Streamlit app"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/credit-scoring-model.git
git push -u origin main
```
Replace `YOUR-USERNAME`. When asked to sign in, use the browser prompt or a **Personal Access Token** (GitHub > Settings > Developer settings > Tokens) as the password.

## Notes
- `.gitignore` keeps the CSV and `.joblib` files out of the repo. Anyone cloning it runs `python run_all.py` to recreate them.
- Add your screenshots to a `screenshots/` folder and reference them in the README:
  `![Prediction page](screenshots/01_prediction.png)`

## Later updates
```bash
git add .
git commit -m "Describe your change"
git push
```

## Submission checklist (CodeAlpha)
- [ ] Repository is public and the link opens
- [ ] README renders correctly and includes screenshots
- [ ] Your real metrics are in the README
- [ ] LinkedIn video posted and tagged **@CodeAlpha**
