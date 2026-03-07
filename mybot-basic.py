#!/usr/bin/env python3
#python mybot-basic.py
#source venv/bin/activate

import csv
from difflib import SequenceMatcher
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import spacy
from textblob import TextBlob
from nltk.sem import Expression
from nltk.inference import ResolutionProver
import pandas
import aiml
import wikipedia
import requests

from tensorflow import keras
from PIL import Image
import numpy as np
from tkinter import filedialog
import tkinter as tk
wikipedia.set_lang("en")

read_expr = Expression.fromstring
nlp = spacy.load("en_core_web_sm")

def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)

    doc = nlp(text)
    lemmas = [token.lemma_ for token in doc if not token.is_stop]

    return " ".join(lemmas)

questions = []
answers = []

with open("worldcup_qa.csv", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        questions.append(preprocess(row["question"]))
        answers.append(row["answer"])

kb = []
data = pandas.read_csv('logical-kb.csv', header=None)
[kb.append(read_expr(row)) for row in data[0]]

for fact in kb:
    if ResolutionProver().prove(read_expr(f"Not({fact})"), kb):
        print("ERROR: Knowledge base contains contradictions.")
        exit()

world_cup_titles = {
    "BRAZIL": 5,
    "GERMANY": 4,
    "ARGENTINA": 3,
    "FRANCE": 2
}

def fuzzy_win_likelihood(country):
    titles = world_cup_titles.get(country, 0)

    if titles >= 4:
        return "Very likely"
    elif titles >= 2:
        return "Likely"
    elif titles == 1:
        return "Possible"
    else:
        return "Unlikely"

model = keras.models.load_model("player_classifier.h5")

class_names = ["messi", "ronaldo"]

def classify_image():
    root = tk.Tk()
    root.withdraw()

    file_path = filedialog.askopenfilename()

    if not file_path:
        print("No image selected.")
        return

    img = Image.open(file_path).resize((128,128))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)

    predicted_class = class_names[np.argmax(prediction)]

    confidence = prediction[0][np.argmax(prediction)]
    print(f"This image is likely {predicted_class} ({confidence*100:.1f}% confidence)") 


vectorizer = TfidfVectorizer(ngram_range=(1,2))
question_vectors = vectorizer.fit_transform(questions)

def get_similar_answer(user_input, threshold=0.35):
    user_input = preprocess(user_input)
    user_vector = vectorizer.transform([user_input])

    similarities = cosine_similarity(user_vector, question_vectors)[0]

    year_match = re.search(r"\b(19|20)\d{2}\b", user_input)

    if year_match:
        year = year_match.group()
        for i, q in enumerate(questions):
            if year in q:
                return answers[i]

    top_indices = similarities.argsort()[-3:][::-1]

    for i in top_indices:
        if similarities[i] >= threshold:
            return answers[i]

    return None

kern = aiml.Kernel()
kern.setTextEncoding(None)
kern.bootstrap(learnFiles="mybot-basic.xml")

def correct_spelling(text):
    blob = TextBlob(text)
    corrected = str(blob.correct())

    original_words = text.lower().split()
    corrected_words = corrected.lower().split()

    if len(original_words) != len(corrected_words):
        return text

    for o, c in zip(original_words, corrected_words):
        if len(c) < 3 and len(o) > 3:
            return text

    if corrected.lower() != text.lower():
        print("Did you mean:", corrected)
        return corrected

    return text

print("Welcome to this chat bot. Please feel free to ask questions from me!")

while True:
    try:
        userInput = input("> ")

        if not userInput.lower().startswith("wikipedia"):
            userInput = correct_spelling(userInput)

    except (KeyboardInterrupt, EOFError):
        print("Bye!")
        break
    
    answer = kern.respond(userInput)
    if answer and not answer.startswith("#"):
        print(answer)

    elif answer.startswith("#"):
        params = answer[1:].split('$')
        cmd = int(params[0])

        if cmd == 0:
            print(params[1])
            break

        elif cmd == 1:
            topic = userInput[9:].strip().replace(" ", "_")

            try:
                url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{topic}"

                headers = {
                    "User-Agent": "AI-Chatbot-Coursework/1.0"
                }

                response = requests.get(url, headers=headers)
                data = response.json()

                if "extract" in data:
                    print(data["extract"])
                else:
                    print("I could not find that topic on Wikipedia.")

            except Exception as e:
                print("Wikipedia request failed:", e)

        elif cmd == 31:
            object_, subject = params[1].split('|')

            object_ = object_.upper()
            subject = subject.upper()

            expr = read_expr(subject + '(' + object_ + ')')

            if ResolutionProver().prove(read_expr(f"Not({expr})"), kb):
                print("That contradicts what I already know.")
            else:
                kb.append(expr)
                print(f"OK, I will remember that {object_} is {subject}")
        
        elif cmd == 32:
            object_, subject = params[1].split('|')

            object_ = object_.upper()
            subject = subject.upper()

            expr = read_expr(subject + '(' + object_ + ')')

            if ResolutionProver().prove(expr, kb):
                print("Correct.")
            elif ResolutionProver().prove(read_expr(f"Not({subject}({object_}))"), kb):
                print("Incorrect.")
            else:
                print("Sorry, I don't know.")
        
        elif cmd == 33:
            country = params[1].strip().upper()
            likelihood = fuzzy_win_likelihood(country)
            print(likelihood)
        
        elif cmd == 50:
           classify_image()

        elif cmd == 99:
            print("I did not get that, please try again.")

    else:
        similar_answer = get_similar_answer(userInput)

        if similar_answer:
            print(similar_answer)
        else:
            print("Sorry, I do not know the answer to that.")