"""Source of the hand-written benchmark: requests and their expected flowcharts.

    python data/benchmark/build_benchmark.py      # writes generate.jsonl and edit.jsonl next to this file

Expected answers are written by hand in a compact notation, not computed by the assistant:

    "Start > Wash Load > Ready? ; Ready? > |Yes| Fold ; Ready? > |No| Wash Load"

`>` chains steps, `;` separates chains, `|label|` labels the next arrow. Shapes follow the
label: Start/End/Begin/Finish are terminals, a trailing `?` is a decision, anything else a step.
Scoring compares node labels and connections (case-insensitive), so arrow labels and shapes
do not affect the score.

The first 20 generation and 10 edit items are the original benchmark. The rest were added
later, with more varied wording ("get rid of", "swap", "there should be ..."), including
requests the rule-based editor cannot parse. None of these labels is used in training
(scripts/make_synthetic_data.py removes any overlap).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from drawio_assistant.diagram import Diagram  # noqa: E402
from drawio_assistant.mermaid import parse_mermaid, to_mermaid  # noqa: E402

TERMINALS = {"start", "end", "begin", "finish", "done", "stop"}


def build(spec: str) -> Diagram:
    d = Diagram()

    def node(label: str):
        label = label.strip()
        shape = "terminal" if label.lower() in TERMINALS else "decision" if label.endswith("?") else "process"
        return d.find(label) or d.add_node(label, shape)

    for chain in spec.split(";"):
        parts = [p.strip() for p in chain.split(">")]
        prev = node(parts[0])
        for part in parts[1:]:
            label = ""
            if part.startswith("|"):
                label, part = part[1:].split("|", 1)
            cur = node(part)
            d.connect(prev, cur, label.strip())
            prev = cur
    return d


def mermaid(spec: str) -> str:
    return to_mermaid(build(spec).renumbered())


GENERATE = [
    ("Plan a tea-brewing flowchart: Start → Boil Kettle → Steep Leaves → Pour Cup → End.",
     "Start > Boil Kettle > Steep Leaves > Pour Cup > End"),
    ("Begin at Start, then go to 'Choose Pizza', then 'Add Toppings', then 'Place Order', and stop at End.",
     "Start > Choose Pizza > Add Toppings > Place Order > End"),
    ("I need a diagram where Start is followed by Measure Flour, then Knead Dough, then Proof Dough, then Bake Bread.",
     "Start > Measure Flour > Knead Dough > Proof Dough > Bake Bread"),
    ("Steps: 1. Start 2. Unlock Bike 3. Ride to Campus 4. Lock Bike 5. End",
     "Start > Unlock Bike > Ride to Campus > Lock Bike > End"),
    ("Flowchart please: Start, Fill Tank, Check Tyres, Drive Off, End.",
     "Start > Fill Tank > Check Tyres > Drive Off > End"),
    ("Model the morning routine: after Start comes 'Wake Up', after that 'Brush Teeth', then 'Eat Breakfast', "
     "and the process ends with End.",
     "Start > Wake Up > Brush Teeth > Eat Breakfast > End"),
    ("Start → Board Train → Ticket Valid? → Find Seat or Pay Penalty.",
     "Start > Board Train > Ticket Valid? ; Ticket Valid? > |Yes| Find Seat ; Ticket Valid? > |No| Pay Penalty"),
    ("Draw how a vending machine works: Start, Insert Coin, then a decision 'Enough Money?'. If yes, Dispense Snack; "
     "if no, Show Balance.",
     "Start > Insert Coin > Enough Money? ; Enough Money? > |Yes| Dispense Snack ; Enough Money? > |No| Show Balance"),
    ("Make a chart that goes from Start to Open Fridge to Grab Milk to Close Fridge.",
     "Start > Open Fridge > Grab Milk > Close Fridge"),
    ("Sketch a hiring flow. Start leads to 'Post Job Ad', which leads to 'Collect Applications', which leads to End.",
     "Start > Post Job Ad > Collect Applications > End"),
    ("Create a loop: Start → Roll Dice → Got Six?; if not, go back to Roll Dice; if yes, Move Token.",
     "Start > Roll Dice > Got Six? ; Got Six? > |Yes| Move Token ; Got Six? > |No| Roll Dice"),
    ("Flowchart for a thermostat: Start, Read Room Temp, then a decision 'Below Target?' which goes to 'Heat Room' "
     "when yes and back to 'Read Room Temp' when no.",
     "Start > Read Room Temp > Below Target? ; Below Target? > |Yes| Heat Room ; Below Target? > |No| Read Room Temp"),
    ("Show a two-node flow: Start then 'Say Hello'.", "Start > Say Hello"),
    ("Build a flowchart: Start, a step 'Water Lawn', and End.", "Start > Water Lawn > End"),
    ("Diagram the checkout: Start → Scan Items → Apply Coupon → Pay at Till → Bag Groceries → End.",
     "Start > Scan Items > Apply Coupon > Pay at Till > Bag Groceries > End"),
    ("Generate a flow where Start leads to 'Login Form', which leads to a decision 'Password Correct?'; yes goes to "
     "'Home Page', no goes to 'Error Banner'.",
     "Start > Login Form > Password Correct? ; Password Correct? > |Yes| Home Page ; "
     "Password Correct? > |No| Error Banner"),
    ("Can you draw Start → Take Photo → Apply Filter → Share Post → End?",
     "Start > Take Photo > Apply Filter > Share Post > End"),
    ("Turn this into a flowchart: Start, then Pack Suitcase, then Call Taxi, then Arrive Airport, then End.",
     "Start > Pack Suitcase > Call Taxi > Arrive Airport > End"),
    ("Start goes to 'Read Email'. 'Read Email' goes to 'Is Spam?'. If it is spam go to 'Move to Junk', otherwise go "
     "to 'Reply to Sender'.",
     "Start > Read Email > Is Spam? ; Is Spam? > |Yes| Move to Junk ; Is Spam? > |No| Reply to Sender"),
    ("Write a flowchart for planting a tree: Start, Choose Spot, Dig Pit, Place Sapling, Water Sapling, End.",
     "Start > Choose Spot > Dig Pit > Place Sapling > Water Sapling > End"),
    ("Make the simplest possible flowchart: Start connected to End.", "Start > End"),
    ("A process with Start, 'Heat Pan', 'Crack Eggs', 'Stir Eggs', 'Plate Omelette' and End, in that order.",
     "Start > Heat Pan > Crack Eggs > Stir Eggs > Plate Omelette > End"),
    ("Show Start → Check Mailbox → Letter Arrived? → Open Letter or Wait a Day; after Wait a Day go back to "
     "Check Mailbox.",
     "Start > Check Mailbox > Letter Arrived? ; Letter Arrived? > |Yes| Open Letter ; "
     "Letter Arrived? > |No| Wait a Day > Check Mailbox"),
    ("Visualise the sequence Start, Warm Up, Run Five Km, Cool Down, Stretch, End.",
     "Start > Warm Up > Run Five Km > Cool Down > Stretch > End"),
    ("flowchart: start -> wash hands -> dry hands -> end", "Start > Wash Hands > Dry Hands > End"),
    ("Draw a flowchart from Start to 'Upload Video' to 'Add Subtitles' to 'Publish Video'.",
     "Start > Upload Video > Add Subtitles > Publish Video"),
    ("Diagram: Start, then decision 'Have Ticket?'. Yes → 'Enter Stadium'. No → 'Buy Ticket', and from 'Buy Ticket' "
     "go to 'Enter Stadium'.",
     "Start > Have Ticket? ; Have Ticket? > |Yes| Enter Stadium ; Have Ticket? > |No| Buy Ticket > Enter Stadium"),
    ("Create a flowchart where Start leads to 'Open Laptop', and 'Open Laptop' leads to End.",
     "Start > Open Laptop > End"),
    ("Please chart: Start → Fill Kettle → Water Boiling? → Make Coffee; if the water isn't boiling, Wait a Minute "
     "and check again.",
     "Start > Fill Kettle > Water Boiling? ; Water Boiling? > |Yes| Make Coffee ; "
     "Water Boiling? > |No| Wait a Minute > Water Boiling?"),
    ("Map out a recipe: Start, Rinse Rice, Cook Rice, Fluff Rice, End.",
     "Start > Rinse Rice > Cook Rice > Fluff Rice > End"),
    ("Start, then 'Swipe Badge', then decision 'Access Granted?' -> 'Open Door' or 'Sound Alarm'.",
     "Start > Swipe Badge > Access Granted? ; Access Granted? > |Yes| Open Door ; Access Granted? > |No| Sound Alarm"),
    ("Flow for returning an item: Start → Request Return → Print Return Label → Drop Off Parcel → Receive Refund → End.",
     "Start > Request Return > Print Return Label > Drop Off Parcel > Receive Refund > End"),
    ("Draw a flowchart with these stages in order: Start, Ideate, Prototype, User Test, End.",
     "Start > Ideate > Prototype > User Test > End"),
    ("Show the steps from Start through Choose Movie and Buy Popcorn to Watch Film.",
     "Start > Choose Movie > Buy Popcorn > Watch Film"),
    ("Draw Start → Charge Phone → Battery Full?; when the battery is full go to Unplug Charger, otherwise back to "
     "Charge Phone.",
     "Start > Charge Phone > Battery Full? ; Battery Full? > |Yes| Unplug Charger ; Battery Full? > |No| Charge Phone"),
    ("Create a decision flowchart: Start → Weekend? → Sleep In (yes) / Set Alarm (no).",
     "Start > Weekend? ; Weekend? > |Yes| Sleep In ; Weekend? > |No| Set Alarm"),
    ("Make a 6-step flowchart: Start, Draft Essay, Edit Essay, Cite Sources, Submit Essay, End.",
     "Start > Draft Essay > Edit Essay > Cite Sources > Submit Essay > End"),
    ("How do I mail a letter? Start, Write Letter, Seal Envelope, Add Stamp, Post Letter, End. Make it a flowchart.",
     "Start > Write Letter > Seal Envelope > Add Stamp > Post Letter > End"),
    ("Chart a flow that starts at Start, passes through 'Order Taxi' and 'Wait for Driver', and ends at End.",
     "Start > Order Taxi > Wait for Driver > End"),
    ("Start → Stand on Scale → Weight Ok? → Celebrate or Adjust Diet.",
     "Start > Stand on Scale > Weight Ok? ; Weight Ok? > |Yes| Celebrate ; Weight Ok? > |No| Adjust Diet"),
    ("Make a flowchart with Begin, 'Lay Bricks', 'Apply Mortar', and Finish.",
     "Begin > Lay Bricks > Apply Mortar > Finish"),
    ("Start to 'Book Flight' to 'Book Hotel' to 'Rent Car' to End, as a flowchart.",
     "Start > Book Flight > Book Hotel > Rent Car > End"),
    ("I want boxes for Start, Feed Fish, Clean Tank, and End, connected one after another.",
     "Start > Feed Fish > Clean Tank > End"),
    ("Start → Open Door → Door Locked? → Use Key or Walk In; after Use Key go to Walk In.",
     "Start > Open Door > Door Locked? ; Door Locked? > |Yes| Use Key > Walk In ; Door Locked? > |No| Walk In"),
    ("Build a quiz flow: Start, Ask Question, decision 'Answer Correct?', yes → Award Point, no → Show Hint, and from "
     "Show Hint go back to Ask Question.",
     "Start > Ask Question > Answer Correct? ; Answer Correct? > |Yes| Award Point ; "
     "Answer Correct? > |No| Show Hint > Ask Question"),
    ("Lay out: Start → Mix Batter → Pour Batter → Flip Pancake → Serve Pancake → End.",
     "Start > Mix Batter > Pour Batter > Flip Pancake > Serve Pancake > End"),
    ("Diagram a pipeline: Start, Load Images, Augment Images, Train Network, Export Weights, End.",
     "Start > Load Images > Augment Images > Train Network > Export Weights > End"),
    ("Draw a flowchart in which Start leads to 'Check Calendar', then 'Free Tonight?' decides between 'Go Out' and "
     "'Stay Home'.",
     "Start > Check Calendar > Free Tonight? ; Free Tonight? > |Yes| Go Out ; Free Tonight? > |No| Stay Home"),
    ("simple flow: Start -> Turn On TV -> Pick Channel -> End", "Start > Turn On TV > Pick Channel > End"),
    ("Make a flowchart: Start; Pick Lock; Lock Opened? If yes then Enter Room, if no then Pick Lock again.",
     "Start > Pick Lock > Lock Opened? ; Lock Opened? > |Yes| Enter Room ; Lock Opened? > |No| Pick Lock"),
    ("Flowchart of a support call: Start → Greet Caller → Identify Problem → Solved? → Thank Caller or Escalate Case.",
     "Start > Greet Caller > Identify Problem > Solved? ; Solved? > |Yes| Thank Caller ; Solved? > |No| Escalate Case"),
    ("Start, Compose Tweet, Proofread Tweet, Post Tweet: draw this as a flow.",
     "Start > Compose Tweet > Proofread Tweet > Post Tweet"),
    ("Make a diagram connecting Start to 'Fold Paper', 'Fold Paper' to 'Crease Edges', and 'Crease Edges' to End.",
     "Start > Fold Paper > Crease Edges > End"),
    ("Create a flowchart: Start → Tap Card → Card Accepted? → Board Bus or Top Up Card.",
     "Start > Tap Card > Card Accepted? ; Card Accepted? > |Yes| Board Bus ; Card Accepted? > |No| Top Up Card"),
    ("Workflow: Start, Receive Parcel, Inspect Parcel, Parcel Damaged?, then Return Parcel if damaged or Shelve "
     "Parcel if not.",
     "Start > Receive Parcel > Inspect Parcel > Parcel Damaged? ; Parcel Damaged? > |Yes| Return Parcel ; "
     "Parcel Damaged? > |No| Shelve Parcel"),
    ("Picture a loop: Start → Draw Card → Ace Drawn?; no goes back to Draw Card; yes goes to Win Round.",
     "Start > Draw Card > Ace Drawn? ; Ace Drawn? > |Yes| Win Round ; Ace Drawn? > |No| Draw Card"),
    ("A flowchart with Start, Pump Tyre, Check Pressure and End, in sequence.",
     "Start > Pump Tyre > Check Pressure > End"),
    ("Start leads to 'Choose Color', 'Choose Color' leads to 'Paint Canvas', 'Paint Canvas' leads to 'Frame Painting'.",
     "Start > Choose Color > Paint Canvas > Frame Painting"),
    ("Draw: Start → Preheat Grill → Season Steak → Grill Steak → Rest Steak → Serve Steak → End.",
     "Start > Preheat Grill > Season Steak > Grill Steak > Rest Steak > Serve Steak > End"),
    ("Design a chart from Start to 'Enter PIN' to 'PIN Correct?' to 'Withdraw Cash' and 'Retain Card'.",
     "Start > Enter PIN > PIN Correct? ; PIN Correct? > |Yes| Withdraw Cash ; PIN Correct? > |No| Retain Card"),
    ("Show a flowchart for voting: Start, Show ID, Receive Ballot, Mark Ballot, Cast Ballot, End.",
     "Start > Show ID > Receive Ballot > Mark Ballot > Cast Ballot > End"),
    ("Create a flow: Start → Plug In Kettle → End.", "Start > Plug In Kettle > End"),
    ("Make a flowchart that begins with Start and ends with End, with 'Order Pizza' in the middle.",
     "Start > Order Pizza > End"),
    ("Start, then 'Hear Noise', then decision 'Is It the Cat?': if yes 'Go Back to Sleep', if no 'Call Police'.",
     "Start > Hear Noise > Is It the Cat? ; Is It the Cat? > |Yes| Go Back to Sleep ; Is It the Cat? > |No| Call Police"),
    ("Steps for a code release: Start → Freeze Code → Run QA → QA Passed? → Release Build or Fix Defects; Fix Defects "
     "returns to Run QA.",
     "Start > Freeze Code > Run QA > QA Passed? ; QA Passed? > |Yes| Release Build ; QA Passed? > |No| Fix Defects > Run QA"),
    ("Draw a flowchart with nodes Start, Buy Seeds, Sow Seeds, Harvest Crop, End, linked in order.",
     "Start > Buy Seeds > Sow Seeds > Harvest Crop > End"),
    ("Flowchart: Start → Measure Room → Buy Paint → Paint Room → End.",
     "Start > Measure Room > Buy Paint > Paint Room > End"),
    ("Please make Start → Open Menu → Select Settings → Toggle Dark Mode → End.",
     "Start > Open Menu > Select Settings > Toggle Dark Mode > End"),
    ("Start → Check Fuel → Fuel Low? → Visit Station or Keep Driving.",
     "Start > Check Fuel > Fuel Low? ; Fuel Low? > |Yes| Visit Station ; Fuel Low? > |No| Keep Driving"),
    ("Make a loop flowchart: Start → Ask Password → Password Strong? → Save Password; if not strong, go back to "
     "Ask Password.",
     "Start > Ask Password > Password Strong? ; Password Strong? > |Yes| Save Password ; "
     "Password Strong? > |No| Ask Password"),
    ("Arrange these into a flowchart, top to bottom: Start, Sketch Logo, Pick Font, Export Logo, End.",
     "Start > Sketch Logo > Pick Font > Export Logo > End"),
    ("Can you visualize Start → Find Recipe → Shop Ingredients → Cook Dinner?",
     "Start > Find Recipe > Shop Ingredients > Cook Dinner"),
    ("Start leads to 'Open Valve'. 'Open Valve' leads to 'Pressure High?'. When yes, go to 'Close Valve'; when no, "
     "go to 'Open Valve'.",
     "Start > Open Valve > Pressure High? ; Pressure High? > |Yes| Close Valve ; Pressure High? > |No| Open Valve"),
    ("Make the flowchart: Begin → Load Dishwasher → Run Dishwasher → Unload Dishwasher → Finish.",
     "Begin > Load Dishwasher > Run Dishwasher > Unload Dishwasher > Finish"),
    ("Show a branching flow: Start → Hungry? → Make Sandwich or Read Book.",
     "Start > Hungry? ; Hungry? > |Yes| Make Sandwich ; Hungry? > |No| Read Book"),
    ("Plot a flow: Start, Install Package, Import Package, Call Function, End.",
     "Start > Install Package > Import Package > Call Function > End"),
    ("I need: Start → Check Inbox → New Message? → Read Message or Close App.",
     "Start > Check Inbox > New Message? ; New Message? > |Yes| Read Message ; New Message? > |No| Close App"),
    ("Draw Start, then 'Fill Bottle', then 'Cap Bottle', then 'Label Bottle', then End.",
     "Start > Fill Bottle > Cap Bottle > Label Bottle > End"),
    ("Create a flow where Start goes to 'Ring Bell', then to 'Door Opened?', which goes to 'Hand Over Gift' if yes "
     "and 'Leave Note' if no.",
     "Start > Ring Bell > Door Opened? ; Door Opened? > |Yes| Hand Over Gift ; Door Opened? > |No| Leave Note"),
    ("Flowchart, please: Start → Rake Leaves → Bag Leaves → End.", "Start > Rake Leaves > Bag Leaves > End"),
]

BASES = {
    "coffee": "Start > Grind Beans > Tamp Grounds > Pull Shot > Steam Milk > Serve Latte > End",
    "library": ("Start > Find Shelf > Scan Card > Card Valid? ; Card Valid? > |Yes| Lend Copy > Stamp Due Date > End ; "
                "Card Valid? > |No| Ask Librarian"),
    "carwash": "Start > Rinse Car > Apply Soap > Scrub Wheels > Dry Car > End",
    "hiring": ("Start > Submit CV > Screen CV > Shortlisted? ; Shortlisted? > |Yes| Interview > Make Offer > End ; "
               "Shortlisted? > |No| Send Rejection > End"),
    "laundry": "Start > Sort Clothes > Wash Load > Spin Dry > Fold Clothes > End",
    "bugfix": ("Start > Reproduce Bug > Bug Confirmed? ; Bug Confirmed? > |Yes| Write Fix > Code Review > Review Passed? ; "
               "Review Passed? > |Yes| Ship Fix > End ; Review Passed? > |No| Write Fix ; "
               "Bug Confirmed? > |No| Close Report"),
    "garden": "Start > Dig Hole > Plant Seed > Add Compost > End",
    "flight": "Start > Enter Booking > Choose Seat > Print Boarding Pass > End",
}

LIBRARY_TAIL = "Card Valid? > |Yes| Lend Copy > Stamp Due Date > End ; Card Valid? > |No| Ask Librarian"
HIRING_TAIL = "Shortlisted? > |No| Send Rejection > End"
BUG_LOOP = "Review Passed? > |Yes| Ship Fix > End ; Review Passed? > |No| Write Fix ; Bug Confirmed? > |No| Close Report"

EDITS = [
    # coffee
    ("coffee", "add 'Warm Cup' after 'Pull Shot'",
     "Start > Grind Beans > Tamp Grounds > Pull Shot > Warm Cup > Steam Milk > Serve Latte > End"),
    ("coffee", "insert a step called 'Weigh Beans' before 'Grind Beans'",
     "Start > Weigh Beans > Grind Beans > Tamp Grounds > Pull Shot > Steam Milk > Serve Latte > End"),
    ("coffee", "put 'Pour Art' between 'Steam Milk' and 'Serve Latte'",
     "Start > Grind Beans > Tamp Grounds > Pull Shot > Steam Milk > Pour Art > Serve Latte > End"),
    ("coffee", "remove 'Tamp Grounds'", "Start > Grind Beans > Pull Shot > Steam Milk > Serve Latte > End"),
    ("coffee", "get rid of the 'Steam Milk' step", "Start > Grind Beans > Tamp Grounds > Pull Shot > Serve Latte > End"),
    ("coffee", "rename 'Serve Latte' to 'Serve Cappuccino'",
     "Start > Grind Beans > Tamp Grounds > Pull Shot > Steam Milk > Serve Cappuccino > End"),
    ("coffee", "change the name of 'Pull Shot' to 'Extract Espresso'",
     "Start > Grind Beans > Tamp Grounds > Extract Espresso > Steam Milk > Serve Latte > End"),
    ("coffee", "add 'Clean Machine' at the end",
     "Start > Grind Beans > Tamp Grounds > Pull Shot > Steam Milk > Serve Latte > Clean Machine > End"),
    ("coffee", "connect 'Serve Latte' to 'Grind Beans'",
     "Start > Grind Beans > Tamp Grounds > Pull Shot > Steam Milk > Serve Latte > End ; Serve Latte > Grind Beans"),
    ("coffee", "disconnect 'Steam Milk' from 'Serve Latte'",
     "Start > Grind Beans > Tamp Grounds > Pull Shot > Steam Milk ; Serve Latte > End"),
    ("coffee", "after 'Grind Beans', add a new step 'Dose Basket'",
     "Start > Grind Beans > Dose Basket > Tamp Grounds > Pull Shot > Steam Milk > Serve Latte > End"),
    # library
    ("library", "add 'Search Catalogue' before 'Find Shelf'",
     f"Start > Search Catalogue > Find Shelf > Scan Card > Card Valid? ; {LIBRARY_TAIL}"),
    ("library", "connect 'Ask Librarian' to 'Scan Card' labeled 'retry'",
     f"Start > Find Shelf > Scan Card > Card Valid? ; {LIBRARY_TAIL} ; Ask Librarian > |retry| Scan Card"),
    ("library", "remove 'Stamp Due Date'",
     "Start > Find Shelf > Scan Card > Card Valid? ; Card Valid? > |Yes| Lend Copy > End ; "
     "Card Valid? > |No| Ask Librarian"),
    ("library", "add 'Renew Card' after 'Ask Librarian'",
     f"Start > Find Shelf > Scan Card > Card Valid? ; {LIBRARY_TAIL} ; Ask Librarian > Renew Card"),
    ("library", "rename 'Lend Copy' to 'Lend Book'",
     "Start > Find Shelf > Scan Card > Card Valid? ; Card Valid? > |Yes| Lend Book > Stamp Due Date > End ; "
     "Card Valid? > |No| Ask Librarian"),
    ("library", "add 'Print Slip' between 'Lend Copy' and 'Stamp Due Date'",
     "Start > Find Shelf > Scan Card > Card Valid? ; Card Valid? > |Yes| Lend Copy > Print Slip > Stamp Due Date > End ; "
     "Card Valid? > |No| Ask Librarian"),
    ("library", "delete 'Find Shelf'", f"Start > Scan Card > Card Valid? ; {LIBRARY_TAIL}"),
    ("library", "link 'Ask Librarian' with 'End'",
     f"Start > Find Shelf > Scan Card > Card Valid? ; {LIBRARY_TAIL} ; Ask Librarian > End"),
    ("library", "remove the arrow from 'Stamp Due Date' to 'End'",
     "Start > Find Shelf > Scan Card > Card Valid? ; Card Valid? > |Yes| Lend Copy > Stamp Due Date ; "
     "Card Valid? > |No| Ask Librarian ; End"),
    ("library", "insert 'Check Fines' between 'Scan Card' and 'Card Valid?'",
     f"Start > Find Shelf > Scan Card > Check Fines > Card Valid? ; {LIBRARY_TAIL}"),
    ("library", "there should be a 'Wave Goodbye' step before 'End'",
     "Start > Find Shelf > Scan Card > Card Valid? ; Card Valid? > |Yes| Lend Copy > Stamp Due Date > Wave Goodbye > End ; "
     "Card Valid? > |No| Ask Librarian"),
    ("library", "remove 'Ask Librarian'",
     "Start > Find Shelf > Scan Card > Card Valid? ; Card Valid? > |Yes| Lend Copy > Stamp Due Date > End"),
    # car wash
    ("carwash", "add 'Wax Car' after 'Dry Car'", "Start > Rinse Car > Apply Soap > Scrub Wheels > Dry Car > Wax Car > End"),
    ("carwash", "drop 'Scrub Wheels'", "Start > Rinse Car > Apply Soap > Dry Car > End"),
    ("carwash", "add 'Vacuum Seats' before 'End'",
     "Start > Rinse Car > Apply Soap > Scrub Wheels > Dry Car > Vacuum Seats > End"),
    ("carwash", "put 'Rinse Again' between 'Scrub Wheels' and 'Dry Car'",
     "Start > Rinse Car > Apply Soap > Scrub Wheels > Rinse Again > Dry Car > End"),
    ("carwash", "rename 'Rinse Car' to 'Pre-Rinse Car'", "Start > Pre-Rinse Car > Apply Soap > Scrub Wheels > Dry Car > End"),
    ("carwash", "connect 'Dry Car' to 'Rinse Car'",
     "Start > Rinse Car > Apply Soap > Scrub Wheels > Dry Car > End ; Dry Car > Rinse Car"),
    ("carwash", "disconnect 'Start' from 'Rinse Car'", "Start ; Rinse Car > Apply Soap > Scrub Wheels > Dry Car > End"),
    ("carwash", "add a step 'Check Paint' right after 'Rinse Car'",
     "Start > Rinse Car > Check Paint > Apply Soap > Scrub Wheels > Dry Car > End"),
    ("carwash", "replace 'Apply Soap' with 'Apply Foam'", "Start > Rinse Car > Apply Foam > Scrub Wheels > Dry Car > End"),
    ("carwash", "remove both 'Scrub Wheels' and 'Dry Car'", "Start > Rinse Car > Apply Soap > End"),
    ("carwash", "swap the order of 'Apply Soap' and 'Scrub Wheels'",
     "Start > Rinse Car > Scrub Wheels > Apply Soap > Dry Car > End"),
    # hiring
    ("hiring", "add 'Phone Screen' between 'Shortlisted?' and 'Interview'",
     f"Start > Submit CV > Screen CV > Shortlisted? ; Shortlisted? > |Yes| Phone Screen > Interview > Make Offer > End ; "
     f"{HIRING_TAIL}"),
    ("hiring", "add 'Check References' after 'Interview'",
     f"Start > Submit CV > Screen CV > Shortlisted? ; Shortlisted? > |Yes| Interview > Check References > Make Offer > End ; "
     f"{HIRING_TAIL}"),
    ("hiring", "remove 'Screen CV'",
     f"Start > Submit CV > Shortlisted? ; Shortlisted? > |Yes| Interview > Make Offer > End ; {HIRING_TAIL}"),
    ("hiring", "rename 'Make Offer' to 'Send Offer'",
     f"Start > Submit CV > Screen CV > Shortlisted? ; Shortlisted? > |Yes| Interview > Send Offer > End ; {HIRING_TAIL}"),
    ("hiring", "add 'Archive CV' after 'Send Rejection'",
     "Start > Submit CV > Screen CV > Shortlisted? ; Shortlisted? > |Yes| Interview > Make Offer > End ; "
     "Shortlisted? > |No| Send Rejection > Archive CV > End"),
    ("hiring", "add 'Take Test' before 'Interview'",
     f"Start > Submit CV > Screen CV > Shortlisted? ; Shortlisted? > |Yes| Take Test > Interview > Make Offer > End ; "
     f"{HIRING_TAIL}"),
    ("hiring", "connect 'Send Rejection' to 'Submit CV'",
     f"Start > Submit CV > Screen CV > Shortlisted? ; Shortlisted? > |Yes| Interview > Make Offer > End ; {HIRING_TAIL} ; "
     "Send Rejection > Submit CV"),
    ("hiring", "disconnect 'Send Rejection' from 'End'",
     "Start > Submit CV > Screen CV > Shortlisted? ; Shortlisted? > |Yes| Interview > Make Offer > End ; "
     "Shortlisted? > |No| Send Rejection"),
    ("hiring", "delete 'Interview'",
     f"Start > Submit CV > Screen CV > Shortlisted? ; Shortlisted? > |Yes| Make Offer > End ; {HIRING_TAIL}"),
    ("hiring", "insert 'Negotiate Salary' between 'Make Offer' and 'End'",
     f"Start > Submit CV > Screen CV > Shortlisted? ; Shortlisted? > |Yes| Interview > Make Offer > Negotiate Salary > End ; "
     f"{HIRING_TAIL}"),
    ("hiring", "change 'Submit CV' to 'Apply Online'",
     f"Start > Apply Online > Screen CV > Shortlisted? ; Shortlisted? > |Yes| Interview > Make Offer > End ; {HIRING_TAIL}"),
    # laundry
    ("laundry", "add 'Iron Shirts' after 'Spin Dry'",
     "Start > Sort Clothes > Wash Load > Spin Dry > Iron Shirts > Fold Clothes > End"),
    ("laundry", "remove 'Sort Clothes'", "Start > Wash Load > Spin Dry > Fold Clothes > End"),
    ("laundry", "add 'Add Detergent' before 'Wash Load'",
     "Start > Sort Clothes > Add Detergent > Wash Load > Spin Dry > Fold Clothes > End"),
    ("laundry", "put 'Hang Clothes' between 'Spin Dry' and 'Fold Clothes'",
     "Start > Sort Clothes > Wash Load > Spin Dry > Hang Clothes > Fold Clothes > End"),
    ("laundry", "rename 'Fold Clothes' to 'Put Away Clothes'",
     "Start > Sort Clothes > Wash Load > Spin Dry > Put Away Clothes > End"),
    ("laundry", "connect 'Fold Clothes' to 'Start'",
     "Start > Sort Clothes > Wash Load > Spin Dry > Fold Clothes > End ; Fold Clothes > Start"),
    ("laundry", "add 'Empty Pockets' as the first step after 'Start'",
     "Start > Empty Pockets > Sort Clothes > Wash Load > Spin Dry > Fold Clothes > End"),
    ("laundry", "take out 'Spin Dry'", "Start > Sort Clothes > Wash Load > Fold Clothes > End"),
    ("laundry", "disconnect 'Wash Load' from 'Spin Dry'", "Start > Sort Clothes > Wash Load ; Spin Dry > Fold Clothes > End"),
    ("laundry", "add 'Check Labels' after 'Sort Clothes'",
     "Start > Sort Clothes > Check Labels > Wash Load > Spin Dry > Fold Clothes > End"),
    ("laundry", "rename 'Wash Load' to 'Machine Wash'", "Start > Sort Clothes > Machine Wash > Spin Dry > Fold Clothes > End"),
    # bug fix
    ("bugfix", "add 'Write Test' between 'Write Fix' and 'Code Review'",
     f"Start > Reproduce Bug > Bug Confirmed? ; Bug Confirmed? > |Yes| Write Fix > Write Test > Code Review > Review Passed? ; "
     f"{BUG_LOOP}"),
    ("bugfix", "add 'Notify Reporter' after 'Ship Fix'",
     "Start > Reproduce Bug > Bug Confirmed? ; Bug Confirmed? > |Yes| Write Fix > Code Review > Review Passed? ; "
     "Review Passed? > |Yes| Ship Fix > Notify Reporter > End ; Review Passed? > |No| Write Fix ; "
     "Bug Confirmed? > |No| Close Report"),
    ("bugfix", "remove 'Code Review'",
     f"Start > Reproduce Bug > Bug Confirmed? ; Bug Confirmed? > |Yes| Write Fix > Review Passed? ; {BUG_LOOP}"),
    ("bugfix", "rename 'Ship Fix' to 'Deploy Fix'",
     "Start > Reproduce Bug > Bug Confirmed? ; Bug Confirmed? > |Yes| Write Fix > Code Review > Review Passed? ; "
     "Review Passed? > |Yes| Deploy Fix > End ; Review Passed? > |No| Write Fix ; Bug Confirmed? > |No| Close Report"),
    ("bugfix", "connect 'Close Report' to 'End'",
     f"Start > Reproduce Bug > Bug Confirmed? ; Bug Confirmed? > |Yes| Write Fix > Code Review > Review Passed? ; "
     f"{BUG_LOOP} ; Close Report > End"),
    ("bugfix", "add 'Ask for Details' after 'Close Report'",
     f"Start > Reproduce Bug > Bug Confirmed? ; Bug Confirmed? > |Yes| Write Fix > Code Review > Review Passed? ; "
     f"{BUG_LOOP} ; Close Report > Ask for Details"),
    ("bugfix", "add 'Triage Bug' before 'Reproduce Bug'",
     f"Start > Triage Bug > Reproduce Bug > Bug Confirmed? ; Bug Confirmed? > |Yes| Write Fix > Code Review > "
     f"Review Passed? ; {BUG_LOOP}"),
    ("bugfix", "disconnect 'Review Passed?' from 'Write Fix'",
     "Start > Reproduce Bug > Bug Confirmed? ; Bug Confirmed? > |Yes| Write Fix > Code Review > Review Passed? ; "
     "Review Passed? > |Yes| Ship Fix > End ; Bug Confirmed? > |No| Close Report"),
    ("bugfix", "delete 'Close Report'",
     "Start > Reproduce Bug > Bug Confirmed? ; Bug Confirmed? > |Yes| Write Fix > Code Review > Review Passed? ; "
     "Review Passed? > |Yes| Ship Fix > End ; Review Passed? > |No| Write Fix"),
    ("bugfix", "insert 'Run CI' between 'Code Review' and 'Review Passed?'",
     f"Start > Reproduce Bug > Bug Confirmed? ; Bug Confirmed? > |Yes| Write Fix > Code Review > Run CI > Review Passed? ; "
     f"{BUG_LOOP}"),
    ("bugfix", "rename 'Reproduce Bug' to 'Reproduce Issue'",
     f"Start > Reproduce Issue > Bug Confirmed? ; Bug Confirmed? > |Yes| Write Fix > Code Review > Review Passed? ; "
     f"{BUG_LOOP}"),
    ("bugfix", "add 'Archive Bug Ticket' at the end",
     "Start > Reproduce Bug > Bug Confirmed? ; Bug Confirmed? > |Yes| Write Fix > Code Review > Review Passed? ; "
     "Review Passed? > |Yes| Ship Fix > Archive Bug Ticket > End ; Review Passed? > |No| Write Fix ; "
     "Bug Confirmed? > |No| Close Report"),
    # garden
    ("garden", "add 'Water Seed' after 'Add Compost'", "Start > Dig Hole > Plant Seed > Add Compost > Water Seed > End"),
    ("garden", "add 'Pick Spot' before 'Dig Hole'", "Start > Pick Spot > Dig Hole > Plant Seed > Add Compost > End"),
    ("garden", "remove 'Add Compost'", "Start > Dig Hole > Plant Seed > End"),
    ("garden", "rename 'Plant Seed' to 'Plant Bulb'", "Start > Dig Hole > Plant Bulb > Add Compost > End"),
    ("garden", "put 'Loosen Soil' between 'Dig Hole' and 'Plant Seed'",
     "Start > Dig Hole > Loosen Soil > Plant Seed > Add Compost > End"),
    ("garden", "connect 'Add Compost' to 'Dig Hole' labeled 'next row'",
     "Start > Dig Hole > Plant Seed > Add Compost > End ; Add Compost > |next row| Dig Hole"),
    ("garden", "add 'Label Row' at the end", "Start > Dig Hole > Plant Seed > Add Compost > Label Row > End"),
    ("garden", "disconnect 'Plant Seed' from 'Add Compost'", "Start > Dig Hole > Plant Seed ; Add Compost > End"),
    ("garden", "insert a decision 'Soil Wet?' after 'Dig Hole'",
     "Start > Dig Hole > Soil Wet? > Plant Seed > Add Compost > End"),
    ("garden", "get rid of 'Dig Hole'", "Start > Plant Seed > Add Compost > End"),
    ("garden", "change 'Add Compost' into 'Add Mulch'", "Start > Dig Hole > Plant Seed > Add Mulch > End"),
    # flight
    ("flight", "add 'Add Bags' after 'Choose Seat'", "Start > Enter Booking > Choose Seat > Add Bags > Print Boarding Pass > End"),
    ("flight", "remove 'Choose Seat'", "Start > Enter Booking > Print Boarding Pass > End"),
    ("flight", "add 'Show Passport' before 'Print Boarding Pass'",
     "Start > Enter Booking > Choose Seat > Show Passport > Print Boarding Pass > End"),
    ("flight", "rename 'Print Boarding Pass' to 'Download Boarding Pass'",
     "Start > Enter Booking > Choose Seat > Download Boarding Pass > End"),
    ("flight", "add 'Seat Still Open?' between 'Choose Seat' and 'Print Boarding Pass'",
     "Start > Enter Booking > Choose Seat > Seat Still Open? > Print Boarding Pass > End"),
    ("flight", "connect 'Print Boarding Pass' to 'Enter Booking'",
     "Start > Enter Booking > Choose Seat > Print Boarding Pass > End ; Print Boarding Pass > Enter Booking"),
    ("flight", "add 'Go to Gate' after 'Print Boarding Pass'",
     "Start > Enter Booking > Choose Seat > Print Boarding Pass > Go to Gate > End"),
    ("flight", "delete 'Enter Booking'", "Start > Choose Seat > Print Boarding Pass > End"),
    ("flight", "disconnect 'Choose Seat' from 'Print Boarding Pass'",
     "Start > Enter Booking > Choose Seat ; Print Boarding Pass > End"),
    ("flight", "insert 'Pay Fee' between 'Enter Booking' and 'Choose Seat'",
     "Start > Enter Booking > Pay Fee > Choose Seat > Print Boarding Pass > End"),
    ("flight", "rename 'Choose Seat' to 'Pick Window Seat'", "Start > Enter Booking > Pick Window Seat > Print Boarding Pass > End"),
]


def main() -> int:
    old_generate = [json.loads(l) for l in (HERE / "generate.jsonl").read_text().splitlines()[:20]]
    old_edit = [json.loads(l) for l in (HERE / "edit.jsonl").read_text().splitlines()[:10]]
    generate = old_generate + [{"instruction": q, "mermaid": mermaid(spec)} for q, spec in GENERATE]
    edit = old_edit + [{"diagram": mermaid(BASES[base]), "instruction": q, "expected": mermaid(spec)}
                       for base, q, spec in EDITS]
    for row in edit:  # every expected answer must differ from the diagram it edits
        assert parse_mermaid(row["diagram"]).structure() != parse_mermaid(row["expected"]).structure() \
            or row["instruction"].startswith("make"), row["instruction"]
    (HERE / "generate.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in generate))
    (HERE / "edit.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in edit))
    print(f"{len(generate)} generation items, {len(edit)} edit items")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
