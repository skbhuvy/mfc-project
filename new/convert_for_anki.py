import re
import argparse

def extract_cards(text):
    """Parses Q: A: format from a string."""
    cards = []
    # This regex finds all "Q:..." and "A:..." blocks
    pattern = re.compile(r"Q:\s*(.*?)\s*\nA:\s*(.*?)(?=\nQ:|\Z)", re.DOTALL)
    for match in pattern.finditer(text):
        q = match.group(1).strip().replace("\n", " ")
        a = match.group(2).strip().replace("\n", "<br>") # Replace newlines with HTML breaks for Anki
        if q and a:
            cards.append((q, a))
    return cards

def main():
    parser = argparse.ArgumentParser(description="Convert generated cards to an Anki-importable format.")
    parser.add_argument("--input", required=True, help="Path to the input file (e.g., data/draft_flashcards.txt).")
    parser.add_argument("--output", required=True, help="Path for the Anki-ready output file (e.g., anki_import.txt).")
    parser.add_argument("--tag", default="GeneratedDSA", help="The tag to add to all cards in Anki.")
    args = parser.parse_args()

    # Read the generated draft file
    with open(args.input, "r", encoding="utf-8") as f:
        content = f.read()

    cards = extract_cards(content)

    if not cards:
        print(f"[ERROR] No cards found in {args.input}. Check the file content.")
        return

    # Write the cards to a new file in Anki format
    with open(args.output, "w", encoding="utf-8") as f:
        for q, a in cards:
            # Format: Question (tab) Answer (tab) Tag (newline)
            f.write(f"{q}\t{a}\t{args.tag}\n")
    
    print(f"[INFO] Successfully converted {len(cards)} cards. You can now import '{args.output}' into Anki.")

if __name__ == "__main__":
    main()