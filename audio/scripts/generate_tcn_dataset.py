import csv
import random

print("Generating dataset...")

# Data arrays
resistors = ["1", "2.2", "3.3", "4.7", "10", "22", "47", "68", "100", "150", 
             "220", "330", "470", "680", "1K", "1.5K", "2.2K", "3.3K", "4.7K", 
             "6.8K", "10K", "15K", "22K", "33K", "47K", "68K", "100K", "220K", 
             "470K", "1M"]

capacitors = ["0.1", "0.22", "0.33", "0.47", "1", "2.2", "3.3", "4.7", "6.8", 
              "10", "22", "33", "47", "68", "100", "220", "330", "470", "680", 
              "1000", "2200"]
voltages = ["10", "16", "25", "50", "100"]

number_words = {
    "0.1": ["zero point one", "point one", "zero one", "0.1", "point 1"],
    "0.22": ["zero point two two", "point two two", "0.22", "point 22"],
    "0.33": ["zero point three three", "point three three", "0.33"],
    "0.47": ["zero point four seven", "point four seven", "0.47"],
    "1": ["one", "1", "a single", "one point zero"],
    "1.5": ["one point five", "one and a half", "1.5", "1 5"],
    "2.2": ["two point two", "two two", "2.2", "2 2"],
    "3.3": ["three point three", "3.3"],
    "4.7": ["four point seven", "four seven", "4.7"],
    "6.8": ["six point eight", "six eight", "6.8"],
    "10": ["ten", "10"],
    "15": ["fifteen", "15"],
    "16": ["sixteen", "16"],
    "22": ["twenty two", "22"],
    "25": ["twenty five", "25", "two five"],
    "33": ["thirty three", "33"],
    "47": ["forty seven", "47"],
    "50": ["fifty", "50", "five zero"],
    "68": ["sixty eight", "68"],
    "100": ["one hundred", "a hundred", "100"],
    "150": ["one fifty", "one hundred fifty", "150"],
    "220": ["two twenty", "two hundred twenty", "220"],
    "330": ["three thirty", "330"],
    "470": ["four seventy", "470"],
    "680": ["six eighty", "680"],
    "1000": ["one thousand", "a thousand", "ten hundred", "1000", "1 k"],
    "2200": ["twenty two hundred", "two point two thousand", "2200", "2.2 k"]
}

clean_carriers = ["grab the", "fetch the", "give me the", "i need the", "find the", "pull the", "get the", "hand me the"]
stutter_carriers = ["uh grab the", "fetch the um", "give me... wait, the", "i need a uh", "can you find the... um", "pull a", "uh... get the", "hand me a... um"]
stt_errors = ["graph the", "catch the", "give me a", "i need to", "pull be", "pitch the", "gab the"]
carriers = clean_carriers * 5 + stutter_carriers * 2 + stt_errors

res_units = ["ohms", "ohm", "homes", "r", "are", ""]
cap_units = ["microfarads", "microfarad", "mikes", "mike", "u f", "uf", "you eff", "micro farads", "m F", "micro", "micron"]
volt_units = ["volts", "volt", "v", "vee", "b"]

def get_res_id(val):
    v = val.replace('.', '_')
    if 'K' not in v and 'M' not in v:
        return f"bin_res_{v}R"
    return f"bin_res_{v}"

def get_cap_id(val, volt):
    v = val.replace('.', '_')
    return f"bin_cap_{v}u_{volt}v"

def make_res_phrase(val):
    carrier = random.choice(carriers)
    unit = random.choice(res_units)
    
    if 'K' in val:
        base_str = val.replace('K', '')
        base = random.choice(number_words.get(base_str, [base_str]))
        mult = random.choice(["k", "kay", "kilo", "thousand", ""])
        phrase = f"{carrier} {base} {mult} {unit}"
    elif 'M' in val:
        base_str = val.replace('M', '')
        base = random.choice(number_words.get(base_str, [base_str]))
        mult = random.choice(["m", "mega", "million", "meg"])
        phrase = f"{carrier} {base} {mult} {unit}"
    else:
        base = random.choice(number_words.get(val, [val]))
        phrase = f"{carrier} {base} {unit}"
        
    phrase = phrase.replace("  ", " ").strip()
    # Tiny chance of STT completely butchering 'point'
    if random.random() < 0.05:
        phrase = phrase.replace("point", random.choice(["point", "pint", "pipe"]))
    return phrase

def make_cap_phrase(val, volt):
    carrier = random.choice(carriers)
    c_unit = random.choice(cap_units)
    v_unit = random.choice(volt_units)
    
    base_c = random.choice(number_words.get(val, [val]))
    base_v = random.choice(number_words.get(volt, [volt]))
    
    if random.random() < 0.3:
        phrase = f"{carrier} {base_v} {v_unit} {base_c} {c_unit}"
    else:
        phrase = f"{carrier} {base_c} {c_unit} {base_v} {v_unit}"
        
    phrase = phrase.replace("  ", " ").strip()
    return phrase

dataset = []
SAMPLES_PER_CLASS = 600

for r in resistors:
    bin_id = get_res_id(r)
    for _ in range(SAMPLES_PER_CLASS):
        dataset.append({"text": make_res_phrase(r), "label": bin_id})
        
for c in capacitors:
    for v in voltages:
        bin_id = get_cap_id(c, v)
        for _ in range(SAMPLES_PER_CLASS):
            dataset.append({"text": make_cap_phrase(c, v), "label": bin_id})
            
none_phrases = [
    "grab the screwdriver", "where are the regulators", "fetch me an inductor",
    "stop the arm", "pause", "hello", "what time is it",
    "grab a 5 volt regulator", "i need a npn transistor",
    "give me the mosfet", "find the diode", "is the soldering iron on",
    "uh just wait a second", "where did i put the solder", "hand me the tweezers",
    "move left", "go to home position", "cancel that", "nevermind",
    "what is the temperature", "turn off the power", "give me a m3 screw",
    "grab the 5 volt line", "i need a 10 henry inductor", "just stop"
]
for _ in range(SAMPLES_PER_CLASS):
    carrier = random.choice(carriers)
    base = random.choice(none_phrases)
    if random.random() < 0.5:
        phrase = f"{carrier} {base.split(' ')[-1]}"
    else:
        phrase = base
    dataset.append({"text": phrase.replace("  ", " ").strip(), "label": "NONE"})

random.shuffle(dataset)

with open("tcn_training_data.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["text", "label"])
    writer.writeheader()
    writer.writerows(dataset)
    
print(f"Generated {len(dataset)} rows.")
