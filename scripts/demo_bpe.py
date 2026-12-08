"""Print the six-round weighted BPE example without using real corpus data."""

import re

from llm.tokenization.bpe_demo import decode_demo, encode_demo_piece, train_demo_bpe


def _display(symbol: str) -> str:
    return symbol.replace(" ", "<space>")


def main() -> None:
    pieces = {tuple("low"): 3, tuple(" low"): 2, tuple(" lower"): 2, tuple(" lowest"): 1}
    result = train_demo_bpe(pieces, list(" elorstw"), target_vocab_size=14)
    print("Weighted classroom BPE (real spaces; <space> is display only)")
    print(f"Initial symbols: {result['initial_symbol_count']}")
    for step in result["history"]:
        print(f"\nRank {step['rank']} candidate frequencies:")
        for pair, count in step["pair_frequencies"].items():
            print(f"  ({_display(pair[0])!r}, {_display(pair[1])!r}): {count}")
        print(f"Selection: {step['selection_rule']}")
        print(f"Merge: {tuple(_display(part) for part in step['selected_pair'])}; ID pair: {step['selected_pair_ids']}")
        print(f"New ID: {step['new_id']}; weighted actual merges: {step['actual_merges']}; symbols: {step['symbol_count']}")
        print("Pieces:", [(tuple(_display(symbol) for symbol in piece), weight) for piece, weight in step["pieces"].items()])
        print("Vocabulary:", {_display(symbol): token_id for symbol, token_id in step["vocab"].items()})
    print("\nFinal vocabulary:", {_display(symbol): token_id for symbol, token_id in result["vocab"].items()})
    print("Merge ranks:", [(rank, _display(a), _display(b)) for rank, (a, b) in enumerate(result["merges"], start=1)])
    reduction = 1 - result["final_symbol_count"] / result["initial_symbol_count"]
    print(f"Length reduction: {reduction:.0%}; stop: {result['stop_reason']}")
    for text in ["low lowest lower", "low west", "lowest"]:
        ids = [token_id for piece in re.findall(r" ?\S+", text) for token_id in encode_demo_piece(piece, result["vocab"], result["merges"])]
        print(f"{text!r} -> {ids} -> {decode_demo(ids, result['vocab'])!r}")


if __name__ == "__main__":
    main()
