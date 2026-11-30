"""Prompt and scoring, faithful to the original ZebraLogic / ZeroEval grid mode.

Source: github.com/WildEval/ZeroEval @ 8c1485edf12c6efb5f69135a562927c5ad484059
  * prompt  : src/templates/ZEBRA_GRID.py (ZEBRA_GRID, verbatim) filled as in src/_TEMPLATES.py::apply_lgp_grid_template
  * parsing : src/evaluation/eval_utils.py::extract_last_complete_json (verbatim)
  * scoring : src/evaluation/zebra_grid_eval.py::eval_model, single-output branch (house-centric exact match after
              lower().strip(); puzzle solved iff all cells correct; unparsed = no answer, 0 cells)
Additions (reported separately, never replacing the ZeroEval metrics):
  * valid_grid: every house present, and every attribute's values are a permutation of the puzzle's values
  * person-centric knowledge cells (person p's value for attribute k), used for the knowledge estimands
"""
import json

ZEBRA_GRID = """
# Example Puzzle 

There are 3 houses, numbered 1 to 3 from left to right, as seen from across the street. Each house is occupied by a different person. Each house has a unique attribute for each of the following characteristics:
 - Each person has a unique name: `Peter`, `Eric`, `Arnold`.
 - Each person has a unique favorite drink: `tea`, `water`, `milk`

## Clues for the Example Puzzle

1. Peter is in the second house.
2. Arnold is directly left of the one who only drinks water.
3. The one who only drinks water is directly left of the person who likes milk.

## Answer to the Example Puzzle

{
    "reasoning": "Given Clue 1, we know Peter is in House 2. According to Clue 2, Arnold is directly left of the one who only drinks water. The person in House 3 cannot be on the left of anyone, so Arnold must be in House 1. Thus, Peter drinks water, and Eric lives in House 3. Then, according to Clue 3, Eric drinks milk. Therefore, Arnold drinks tea.",
    "solution": {
        "House 1": {
            "Name": "Arnold",
            "Drink": "tea"
        },
        "House 2": {
            "Name": "Peter",
            "Drink": "water"
        },
        "House 3": {
            "Name": "Eric",
            "Drink": "milk"
        }
    }
}

# Puzzle to Solve 

{puzzle}


# Instruction

Now please solve the above puzzle. Present your reasoning and solution in the following json format:

{json_template}

"""


def build_prompt(puzzle, solution):
    """= ZeroEval apply_lgp_grid_template(item) with item = {puzzle, solution}"""
    prompt_str = ZEBRA_GRID[:]
    prompt_str = prompt_str.replace("{puzzle}", puzzle)
    num_houses = len(solution["rows"])
    columns = solution["header"]
    assert columns[0] == "House"
    json_template = {"reasoning": "___", "solution": {}}
    for i in range(num_houses):
        json_template["solution"][f'House {i+1}'] = {columns[j]: "___" for j in range(1, len(columns))}
    json_str = json.dumps(json_template, indent=4)
    prompt_str = prompt_str.replace("{json_template}", json_str)
    return prompt_str


def extract_last_complete_json(s):
    # Stack to keep track of opening and closing braces   (verbatim from ZeroEval eval_utils.py)
    stack = []
    last_json_start = None
    last_json_str = None

    for i, char in enumerate(s):
        if char == '{':
            stack.append(i)
            if last_json_start is None:
                last_json_start = i
        elif char == '}':
            if stack:
                start = stack.pop()
                if not stack:
                    # Complete JSON object found
                    last_json_str = s[last_json_start:i+1]
                    last_json_start = None

    # Load the last JSON object
    if last_json_str:
        try:
            return json.loads(last_json_str.replace("\n", ""))
        except json.JSONDecodeError:
            pass

    return None


def score_zeroeval(output, solution):
    """ZeroEval single-output scoring. Returns parsed, correct_cells, total_cells, solved, prediction_table."""
    num_houses = len(solution["rows"]); columns = solution["header"]; assert columns[0] == "House"
    solution_table = {f'House {i+1}': {columns[j]: solution["rows"][i][j] for j in range(1, len(columns))} for i in range(num_houses)}
    total = num_houses * (len(columns) - 1)
    p = extract_last_complete_json(output or '')
    if p is None or "solution" not in p or p["solution"] is None:
        return dict(parsed=False, correct_cells=0, total_cells=total, solved=False, table=None)
    prediction_table = p["solution"]; correct = 0
    for house in solution_table:
        for column in solution_table[house]:
            if isinstance(prediction_table, dict) and house in prediction_table and isinstance(prediction_table[house], dict) \
                    and column in prediction_table[house]:
                truth_cell = solution_table[house][column].lower().strip()
                v = prediction_table[house][column]
                if v is None or len(v) == 0: continue
                if type(v) == list: predicted_cell = str(v[0]).lower().strip()
                elif type(v) == str: predicted_cell = v.lower().strip()
                else: continue          # ZeroEval raises ValueError here; we count the cell as wrong instead
                if truth_cell == predicted_cell: correct += 1
    return dict(parsed=True, correct_cells=correct, total_cells=total, solved=correct == total, table=prediction_table)


def valid_grid(table, solution):
    """our addition: all houses present with every column, and each column's values are a permutation of the gold values"""
    if not isinstance(table, dict): return False
    n = len(solution["rows"]); cols = solution["header"][1:]
    for c_i, c in enumerate(cols, 1):
        got = []
        for h in range(1, n + 1):
            row = table.get(f'House {h}')
            if not isinstance(row, dict) or not isinstance(row.get(c), str): return False
            got.append(row[c].lower().strip())
        if sorted(got) != sorted(r[c_i].lower().strip() for r in solution["rows"]): return False
    return True
