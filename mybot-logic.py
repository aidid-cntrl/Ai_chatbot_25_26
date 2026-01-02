# This is the starting point for developing task-b of the chatbot project.
# Note: Do not start the whole project from this source code! 
# rather, once you have your task-a ready, manage to incorporate it with this source code.
# Notice to the incomplete tasks below - indicated with ">>"

#######################################################
#  Initialise NLTK Inference
from nltk.sem import Expression
from nltk.inference import ResolutionProver
read_expr = Expression.fromstring

#  Initialise Knowledgebase. 
import pandas
kb=[]
data = pandas.read_csv('logical-kb.csv', header=None)
[kb.append(read_expr(row)) for row in data[0]]
# >>> ADD SOME CODES here for checking KB integrity (no contradiction), 
# otherwise show an error message and terminate

# Explanation rules for logical conflicts
explanations = {
    ("UEFA_MEMBER", "CONMEBOL_MEMBER"):
        "because CONMEBOL members cannot be UEFA members",
    ("CONMEBOL_MEMBER", "UEFA_MEMBER"):
        "because UEFA members cannot be CONMEBOL members"
}

# World Cup titles (used for fuzzy reasoning)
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


for fact in kb:
    if ResolutionProver().prove(read_expr(f"Not({fact})"), kb):
        print("ERROR: Knowledge base contains contradictions.")
        exit()

#  Initialise AIML agent
import aiml
# Create a Kernel object. No string encoding (all I/O is unicode)
kern = aiml.Kernel()
kern.setTextEncoding(None)
kern.bootstrap(learnFiles="mybot-logic.xml")

# Welcome user
print("Welcome to this chat bot. Please feel free to ask questions from me!")

# Main loop
while True:
    #get user input
    try:
        userInput = input("> ")
    except (KeyboardInterrupt, EOFError) as e:
        print("Bye!")
        break
    responseAgent = 'aiml'
    #activate selected response agent
    if responseAgent == 'aiml':
        answer = kern.respond(userInput)
    #post-process the answer for commands
    if answer and answer[0] == '#':
        params = answer[1:].split('$')
        cmd = int(params[0])
        if cmd == 0:
            print(params[1])
            break
        # >> YOU should already had some other "if" blocks here from task-a - you may incorporate them here.
        
        # Here are the processing of the new logical component:
        elif cmd == 31:
            object_, subject = params[1].split('|')

            # 🔧 FIX: normalise symbols
            object_ = object_.upper()
            subject = subject.upper()

            expr = read_expr(subject + '(' + object_ + ')')

            # Check contradiction BEFORE adding
            if ResolutionProver().prove(read_expr(f"Not({expr})"), kb):
                print("That contradicts what I already know.")
            else:
                kb.append(expr)
                print(f"OK, I will remember that {object_} is {subject}")

        # CHECK THAT * IS *
        # Three-valued logic model:
        # TRUE     -> statement provable
        # FALSE    -> negation provable
        # UNKNOWN  -> neither provable nor false
        elif cmd == 32:
            object_, subject = params[1].split('|')

            # 🔧 FIX: normalise symbols
            object_ = object_.upper()
            subject = subject.upper()

            expr = read_expr(subject + '(' + object_ + ')')

            # TRUE
            if ResolutionProver().prove(expr, kb):
                print("Correct.")
            # FALSE
            elif ResolutionProver().prove(read_expr(f"Not({subject}({object_}))"), kb):
                reason = None
                for (s, other), msg in explanations.items():
                    if subject == s:
                        other_expr = read_expr(f"{other}({object_})")
                        if ResolutionProver().prove(other_expr, kb):
                            reason = msg
                            break

                if reason:
                    print(f"Incorrect, {reason}.")
                else:
                    print("Incorrect.")


            # UNKNOWN
            else:
                print("Sorry, I don't know.")
        
        elif cmd == 33:
            country = params[1].strip().upper()
            likelihood = fuzzy_win_likelihood(country)
            print(f"{likelihood}.")


             
        elif cmd == 99:
            print("I did not get that, please try again.")
    else:
        print(answer)