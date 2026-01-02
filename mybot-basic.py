#!/usr/bin/env python3
#python mybot-basic.py
#source venv/bin/activate

import csv
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import spacy
# A basic chatbot design --- a starting point for developing your own chatbot

#######################################################
#  Initialise AIML agent
import aiml
import wikipedia
# Create a Kernel object. 
nlp = spacy.load("en_core_web_sm")

def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)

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


vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(questions)

def get_similar_answer(user_input, threshold=0.25):
    user_input = preprocess(user_input)
    user_vector = vectorizer.transform([user_input])

    similarities = cosine_similarity(user_vector, question_vectors)
    best_index = similarities.argmax()
    best_score = similarities[0][best_index]

    if best_score >= threshold:
        return answers[best_index]
    else:
        return None



kern = aiml.Kernel()
kern.setTextEncoding(None)
kern.bootstrap(learnFiles="mybot-basic.xml")

# Welcome user
print("Welcome to this chat bot. Please feel free to ask questions from me!")

# Main loop
while True:
    #get user input
    try:
        userInput = input("> ")
    except (KeyboardInterrupt, EOFError):
        print("Bye!")
        break
    
    answer = kern.respond(userInput)
    #post-process the answer for commands
    if answer and not answer.startswith("#"):
        print(answer)

    # AIML command response
    elif answer.startswith("#"):
        params = answer[1:].split('$')
        cmd = int(params[0])

        if cmd == 0:
            print(params[1])
            break

        elif cmd == 1:
            try:
                summary = wikipedia.summary(params[1], sentences=3, auto_suggest=True)
                print(summary)
            except:
                print("Sorry, I do not know that. Be more specific!")

        elif cmd == 99:
            print("I did not get that, please try again.")

    else:
        similar_answer = get_similar_answer(userInput)

        if similar_answer:
            print(similar_answer)
        else:
            print("Sorry, I do not know the answer to that.")