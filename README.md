# IDEACT

IDEACT is an AI-powered platform that analyzes problem statements, maps them to Sustainable Development Goals (SDGs), and generates project ideas and execution roadmaps using machine learning and NLP.


## Features

- SDG Classification using Machine Learning
- NLP-based Problem Analysis
- Similar Problem Recommendation
- AI-powered Project Idea Generation
- Week-wise Execution Roadmaps
- FastAPI Backend
- Interactive Frontend


## Tech Stack

### Backend
- Python
- FastAPI
- Scikit-learn
- NLTK

### Machine Learning
- TF-IDF Vectorization
- Logistic Regression
- OneVsRestClassifier
- Cosine Similarity

### Frontend
- HTML
- CSS
- JavaScript


## Project Workflow

1. User enters problem statement
2. NLP preprocessing is applied
3. TF-IDF converts text into vectors
4. ML model predicts SDGs
5. Similar problems are retrieved
6. Ideas and roadmaps are generated


### Backend
```bash
cd backend
uvicorn main:app --reload
```bash
cd backend
uvicorn main:app --reload
