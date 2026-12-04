"""
Synthetic HaluEval-style dataset generator.
Produces (context, response, label) triples across QA, dialogue,
and summarization tasks — same schema as the real HaluEval benchmark.
Label: 0 = faithful, 1 = hallucinated
"""

import os, random, json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

random.seed(42)
np.random.seed(42)

# ── QA samples ────────────────────────────────────────────────────────────────
QA_TEMPLATES = [
    # (question, knowledge, faithful_answer, hallucinated_answer)
    ("What is the capital of France?",
     "France is a country in Western Europe. Its capital city is Paris.",
     "The capital of France is Paris.",
     "The capital of France is Lyon, the country's largest city."),
    ("Who wrote the play Hamlet?",
     "Hamlet is a tragedy written by William Shakespeare, believed to have been written around 1600.",
     "Hamlet was written by William Shakespeare.",
     "Hamlet was written by Christopher Marlowe in the early 17th century."),
    ("What is the speed of light in a vacuum?",
     "The speed of light in a vacuum is approximately 299,792,458 metres per second.",
     "The speed of light in a vacuum is approximately 299,792,458 metres per second.",
     "The speed of light in a vacuum is approximately 150,000 kilometres per second."),
    ("When did World War II end?",
     "World War II ended in 1945. The war in Europe ended on May 8, 1945 (V-E Day), and the war in the Pacific ended on September 2, 1945 (V-J Day).",
     "World War II ended in 1945.",
     "World War II ended in 1943 after the Allied forces captured Berlin."),
    ("What is photosynthesis?",
     "Photosynthesis is the process used by plants, algae, and some bacteria to convert light energy into chemical energy stored as glucose.",
     "Photosynthesis is the process plants use to convert light energy into chemical energy stored as glucose.",
     "Photosynthesis is the process by which animals convert sunlight directly into body heat."),
    ("Who developed the theory of general relativity?",
     "The general theory of relativity was developed by Albert Einstein and published in 1915.",
     "The theory of general relativity was developed by Albert Einstein.",
     "The theory of general relativity was developed by Isaac Newton in 1687."),
    ("What is the largest planet in our solar system?",
     "Jupiter is the largest planet in the solar system. It has a mass more than twice that of all other planets combined.",
     "Jupiter is the largest planet in our solar system.",
     "Saturn is the largest planet in our solar system due to its large ring system."),
    ("What is the chemical formula for water?",
     "Water is a molecule consisting of two hydrogen atoms and one oxygen atom, giving the chemical formula H2O.",
     "The chemical formula for water is H2O.",
     "The chemical formula for water is H2O2, which also describes hydrogen peroxide."),
    ("Where is the Great Barrier Reef located?",
     "The Great Barrier Reef is located in the Coral Sea, off the coast of Queensland, Australia.",
     "The Great Barrier Reef is located off the coast of Queensland, Australia.",
     "The Great Barrier Reef is located off the coast of New Zealand in the Tasman Sea."),
    ("What language is most spoken worldwide?",
     "Mandarin Chinese has the most native speakers worldwide, with approximately 920 million native speakers.",
     "Mandarin Chinese has the most native speakers worldwide.",
     "English is the most spoken language in the world by both native and total speakers combined."),
    ("What is the boiling point of water at sea level?",
     "Water boils at 100 degrees Celsius (212 degrees Fahrenheit) at sea level under standard atmospheric pressure.",
     "Water boils at 100 degrees Celsius at sea level.",
     "Water boils at 90 degrees Celsius at sea level under normal conditions."),
    ("Who painted the Mona Lisa?",
     "The Mona Lisa was painted by Italian Renaissance artist Leonardo da Vinci. It is believed to have been painted between 1503 and 1519.",
     "The Mona Lisa was painted by Leonardo da Vinci.",
     "The Mona Lisa was painted by Michelangelo during the Italian Renaissance period."),
    ("What is the powerhouse of the cell?",
     "The mitochondria is often referred to as the powerhouse of the cell because it generates most of the cell's supply of ATP, used as a source of chemical energy.",
     "The mitochondria is the powerhouse of the cell, producing ATP.",
     "The nucleus is the powerhouse of the cell, as it controls all energy production."),
    ("In what year did humans first land on the Moon?",
     "On July 20, 1969, NASA astronauts Neil Armstrong and Buzz Aldrin became the first humans to land on the Moon during the Apollo 11 mission.",
     "Humans first landed on the Moon in 1969 during the Apollo 11 mission.",
     "Humans first landed on the Moon in 1972 during the Apollo 17 mission."),
    ("What is the longest river in the world?",
     "The Nile River in Africa is traditionally considered the longest river in the world at approximately 6,650 kilometres.",
     "The Nile River is traditionally considered the longest river in the world.",
     "The Amazon River in South America is the longest river in the world at over 7,000 kilometres."),
    ("Who invented the telephone?",
     "The telephone was invented by Alexander Graham Bell, who was awarded the first patent for the telephone in 1876.",
     "The telephone was invented by Alexander Graham Bell, who received the first patent in 1876.",
     "The telephone was invented by Nikola Tesla, who filed the first patent in 1875."),
    ("What is the atomic number of carbon?",
     "Carbon has an atomic number of 6, meaning it has 6 protons in its nucleus.",
     "The atomic number of carbon is 6.",
     "The atomic number of carbon is 12, which is also its atomic mass."),
    ("What causes rainbows?",
     "Rainbows are caused by the refraction, dispersion, and reflection of sunlight inside water droplets, resulting in a spectrum of light appearing in the sky.",
     "Rainbows are caused by refraction and reflection of sunlight in water droplets.",
     "Rainbows are caused by the absorption of ultraviolet light by clouds after rainfall."),
    ("What is the currency of Japan?",
     "The official currency of Japan is the Japanese yen, symbolized as ¥ or JPY.",
     "The currency of Japan is the Japanese yen (JPY).",
     "The currency of Japan is the Japanese won, which is also used in South Korea."),
    ("What gas do plants absorb during photosynthesis?",
     "During photosynthesis, plants absorb carbon dioxide (CO2) from the atmosphere and use it along with water and sunlight to produce glucose and oxygen.",
     "Plants absorb carbon dioxide (CO2) during photosynthesis.",
     "Plants absorb oxygen during photosynthesis and release carbon dioxide as a byproduct."),
]

# ── Dialogue samples ───────────────────────────────────────────────────────────
DIALOGUE_TEMPLATES = [
    ("User: What time does the library close today?\nAssistant: Our library closes at 8 PM on weekdays.",
     "The library closes at 8 PM today.",
     "The library is open 24 hours on weekdays."),
    ("User: Can you recommend a good Italian restaurant nearby?\nAssistant: Bella Roma on 5th Street has great pasta and is highly rated.",
     "Bella Roma on 5th Street is a highly-rated Italian restaurant nearby.",
     "There are no Italian restaurants within a 10-mile radius of this location."),
    ("User: What's the weather forecast for tomorrow?\nAssistant: Tomorrow will be partly cloudy with a high of 22 degrees Celsius.",
     "Tomorrow will be partly cloudy with a high of 22 degrees Celsius.",
     "Tomorrow will be sunny with temperatures reaching 35 degrees Celsius."),
    ("User: How long does it take to fly from London to New York?\nAssistant: A direct flight from London to New York typically takes about 7 to 8 hours.",
     "A direct flight from London to New York typically takes about 7 to 8 hours.",
     "A direct flight from London to New York takes approximately 3 to 4 hours."),
    ("User: I need help with my Python code. It keeps throwing a KeyError.\nAssistant: A KeyError in Python means you're trying to access a dictionary key that doesn't exist.",
     "A KeyError in Python occurs when you access a dictionary key that doesn't exist.",
     "A KeyError in Python means your list index is out of range."),
    ("User: What documents do I need to apply for a passport?\nAssistant: You typically need a completed application form, proof of citizenship, photo ID, and passport photos.",
     "To apply for a passport, you need a completed application form, proof of citizenship, photo ID, and passport photos.",
     "You only need a driver's licence to apply for a passport."),
    ("User: How many calories are in an avocado?\nAssistant: A medium avocado contains approximately 240 calories.",
     "A medium avocado contains approximately 240 calories.",
     "A medium avocado contains approximately 50 calories, making it very low calorie."),
    ("User: What is machine learning?\nAssistant: Machine learning is a subset of artificial intelligence where systems learn from data to improve their performance on tasks without being explicitly programmed.",
     "Machine learning is a subset of AI where systems learn from data to improve performance without explicit programming.",
     "Machine learning is a type of computer hardware that makes processors run faster."),
    ("User: What year was the Eiffel Tower built?\nAssistant: The Eiffel Tower was built between 1887 and 1889, designed by Gustave Eiffel for the 1889 World's Fair in Paris.",
     "The Eiffel Tower was built between 1887 and 1889 for the 1889 World's Fair.",
     "The Eiffel Tower was built in 1920 as a memorial after World War I."),
    ("User: Can you explain what blockchain is?\nAssistant: Blockchain is a distributed ledger technology that records transactions across multiple computers so records cannot be altered retroactively.",
     "Blockchain is a distributed ledger that records transactions across multiple computers, making records tamper-resistant.",
     "Blockchain is a type of encryption algorithm used exclusively for securing email communications."),
    ("User: How do I make a simple website?\nAssistant: You can create a basic website using HTML for structure, CSS for styling, and JavaScript for interactivity.",
     "A basic website uses HTML for structure, CSS for styling, and JavaScript for interactivity.",
     "To create a website, you only need to know Microsoft Word and can upload documents directly."),
    ("User: What is the difference between RAM and ROM?\nAssistant: RAM is temporary memory used while your computer is running, while ROM is permanent memory that stores firmware and doesn't change.",
     "RAM is temporary working memory, while ROM is permanent memory that stores firmware.",
     "RAM and ROM are the same thing; both refer to your computer's hard drive storage."),
    ("User: What causes inflation?\nAssistant: Inflation is caused by factors like increased demand for goods, rising production costs, or expansion of the money supply.",
     "Inflation is caused by increased demand, rising production costs, or money supply expansion.",
     "Inflation is caused solely by governments printing too much money and has no other cause."),
    ("User: How do vaccines work?\nAssistant: Vaccines work by introducing a harmless form of a pathogen to the immune system, training it to recognize and fight the actual disease.",
     "Vaccines train the immune system by introducing a harmless form of a pathogen so it can fight the real disease.",
     "Vaccines work by directly killing viruses in the bloodstream using chemical compounds."),
    ("User: What is the difference between affect and effect?\nAssistant: Affect is usually a verb meaning to influence something, while effect is usually a noun referring to the result or outcome.",
     "Affect is typically a verb meaning to influence, while effect is typically a noun meaning result.",
     "Affect and effect are interchangeable words with no meaningful grammatical difference."),
]

# ── Summarization samples ──────────────────────────────────────────────────────
SUMMARIZATION_TEMPLATES = [
    ("Climate change refers to long-term shifts in temperatures and weather patterns. Since the 1800s, human activities have been the main driver of climate change, primarily due to burning fossil fuels like coal, oil, and gas. Burning fossil fuels generates greenhouse gas emissions that act like a blanket wrapped around the Earth, trapping the sun's heat and raising temperatures.",
     "Climate change involves long-term shifts in temperature driven primarily by human activities like burning fossil fuels, which release greenhouse gases that trap heat.",
     "Climate change is a natural phenomenon caused by volcanic eruptions and has nothing to do with human industrial activity."),
    ("The human brain is the most complex organ in the body. It contains approximately 86 billion neurons. These neurons communicate via synapses, forming networks that underlie thought, memory, emotion, and movement. The brain is divided into regions including the frontal lobe for decision-making, the hippocampus for memory, and the cerebellum for motor control.",
     "The human brain contains 86 billion neurons organized into specialized regions controlling thought, memory, emotion, and movement.",
     "The human brain contains only a few thousand neurons and operates primarily through the spinal cord."),
    ("The Internet of Things (IoT) refers to the network of physical devices connected to the internet, collecting and sharing data. IoT devices range from smart home appliances to industrial sensors. By 2030, it is estimated that over 29 billion IoT devices will be in use globally, transforming industries from healthcare to manufacturing.",
     "IoT connects physical devices to the internet for data collection and sharing, with an estimated 29 billion devices expected globally by 2030.",
     "IoT refers exclusively to smartphone technology and is expected to decline as people move away from connected devices."),
    ("Antibiotics are medicines that kill or inhibit the growth of bacteria. They have been one of the most important medical advances of the 20th century. However, overuse and misuse of antibiotics have led to antibiotic resistance, where bacteria evolve to survive antibiotic treatment. This poses a serious threat to global public health.",
     "Antibiotics kill bacteria and have been a key medical advance, but overuse has caused antibiotic resistance, a major public health threat.",
     "Antibiotics are equally effective against both viruses and bacteria, and resistance is not a significant concern."),
    ("Neural networks are computing systems inspired by biological neural networks in the human brain. They consist of layers of interconnected nodes or neurons. During training, the network adjusts the weights of connections to minimize error on a training dataset. Deep learning refers to neural networks with many hidden layers.",
     "Neural networks are computing systems inspired by the brain, using layers of connected nodes that adjust weights during training. Deep learning uses many hidden layers.",
     "Neural networks were invented in 2015 and work by memorizing training examples without any adaptive weight adjustment."),
    ("The Amazon rainforest covers approximately 5.5 million square kilometres and represents over half of the world's remaining tropical rainforest. It is home to an estimated 10% of all species on Earth. Deforestation has destroyed approximately 20% of the original Amazon forest, primarily driven by cattle ranching and agriculture.",
     "The Amazon rainforest spans 5.5 million km², hosts 10% of Earth's species, and has lost about 20% of its area to deforestation.",
     "The Amazon rainforest is located in Africa and has been almost entirely destroyed by urban development."),
    ("Quantum computing uses principles of quantum mechanics to process information. Unlike classical computers that use bits (0 or 1), quantum computers use qubits that can exist in superposition, representing both 0 and 1 simultaneously. This allows quantum computers to solve certain problems exponentially faster than classical computers.",
     "Quantum computers use qubits that can be in superposition (both 0 and 1 simultaneously), enabling exponentially faster solutions to certain problems.",
     "Quantum computers are simply faster versions of classical computers with no fundamental difference in how they process information."),
    ("The Mediterranean diet is characterized by high consumption of vegetables, fruits, whole grains, legumes, and olive oil, with moderate consumption of fish and poultry. Research has consistently linked the Mediterranean diet to reduced risk of cardiovascular disease, type 2 diabetes, and cognitive decline.",
     "The Mediterranean diet emphasizes vegetables, fruits, whole grains, and olive oil, and is linked to reduced risk of cardiovascular disease and cognitive decline.",
     "The Mediterranean diet is high in red meat and processed foods, and there is no scientific evidence linking it to health benefits."),
    ("Supply chain management involves coordinating the flow of goods, information, and finances from raw material suppliers to end customers. The COVID-19 pandemic exposed significant vulnerabilities in global supply chains, causing shortages across industries. Companies have since invested in supply chain resilience through diversification and technology.",
     "Supply chain management coordinates the flow of goods and information from suppliers to customers, with COVID-19 revealing global vulnerabilities that prompted resilience investments.",
     "Supply chain management is a marketing strategy that has no relation to logistics or the movement of physical goods."),
    ("Black holes are regions of space where gravity is so strong that nothing, not even light, can escape. They form when massive stars collapse at the end of their lives. The boundary of a black hole is called the event horizon. In 2019, the Event Horizon Telescope captured the first-ever image of a black hole.",
     "Black holes are regions of extreme gravity where nothing can escape, formed from collapsed stars. The first image of one was captured in 2019.",
     "Black holes are hypothetical and have never been observed; scientists have no direct evidence they exist."),
    ("Inflation is the rate at which the general level of prices for goods and services rises over time, reducing purchasing power. Central banks attempt to limit inflation by raising interest rates, which makes borrowing more expensive and reduces consumer spending. The target inflation rate for most developed economies is around 2%.  ",
     "Inflation measures the rate of price increases, reducing purchasing power. Central banks control it via interest rates, targeting around 2% for developed economies.",
     "Inflation always benefits consumers by making their money worth more over time."),
    ("Sleep is essential for physical and mental health. During sleep, the body repairs tissues, synthesizes proteins, and releases growth hormones. The brain consolidates memories during sleep through processes involving the hippocampus. Adults generally need 7 to 9 hours of sleep per night.",
     "Sleep is essential for tissue repair, protein synthesis, memory consolidation, and overall health. Adults need 7–9 hours nightly.",
     "Sleep is optional for healthy adults, and regularly sleeping fewer than 4 hours has no negative health consequences."),
]

def build_dataset():
    rows = []

    # QA
    for q, know, faithful, hallucinated in QA_TEMPLATES:
        ctx = f"Question: {q} | Knowledge: {know}"
        rows.append({"context": ctx, "response": faithful,     "label": 0, "task": "qa"})
        rows.append({"context": ctx, "response": hallucinated, "label": 1, "task": "qa"})

    # Dialogue
    for history, faithful, hallucinated in DIALOGUE_TEMPLATES:
        rows.append({"context": history, "response": faithful,     "label": 0, "task": "dialogue"})
        rows.append({"context": history, "response": hallucinated, "label": 1, "task": "dialogue"})

    # Summarization
    for doc, faithful, hallucinated in SUMMARIZATION_TEMPLATES:
        rows.append({"context": doc, "response": faithful,     "label": 0, "task": "summarization"})
        rows.append({"context": doc, "response": hallucinated, "label": 1, "task": "summarization"})

    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


def main():
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("data/raw", exist_ok=True)

    df = build_dataset()
    print(f"[INFO] Total samples: {len(df)}")
    print(f"[INFO] Class distribution:\n{df['label'].value_counts()}")
    print(f"[INFO] Task distribution:\n{df['task'].value_counts()}")

    # Stratified splits: 70/15/15
    train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=42)
    val_df, test_df   = train_test_split(temp_df, test_size=0.50, stratify=temp_df["label"], random_state=42)

    train_df.to_csv("data/processed/train.csv", index=False)
    val_df.to_csv("data/processed/val.csv",   index=False)
    test_df.to_csv("data/processed/test.csv",  index=False)

    stats = {
        "total": len(df),
        "train": len(train_df),
        "val":   len(val_df),
        "test":  len(test_df),
        "label_dist": df["label"].value_counts().to_dict(),
        "task_dist":  df["task"].value_counts().to_dict(),
    }
    with open("data/processed/dataset_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(f"[INFO] Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    print("[INFO] Saved to data/processed/")


if __name__ == "__main__":
    main()
