SIMPLE_DEMO_CASES = (
    {
        "source_index": 10,
        "instruction": (
            "Rewrite the given sentence using formal language and context-appropriate words.\n\n"
            "Input:\nIt's a bummer that my mom won't let me go out."
        ),
        "reference": (
            "It is unfortunate that my mother has not given me permission to leave the house."
        ),
    },
    {
        "source_index": 96,
        "instruction": "Name a sport that is played using a ball",
        "reference": (
            "There are many different sports that involve playing with a ball, including "
            "football, basketball, tennis, volleyball, rugby, cricket, and golf."
        ),
    },
    {
        "source_index": 104,
        "instruction": (
            "Design an algorithm for this task.\n\n"
            "Input:\nCreate a program to calculate the area of a circle"
        ),
        "reference": (
            "Step 1: Read the circle radius r. Step 2: Calculate A = \u03c0r^2. "
            "Step 3: Output A."
        ),
    },
    {
        "source_index": 151,
        "instruction": (
            "Explain the given concept in one sentence.\n\nInput:\nAlgorithmic complexity"
        ),
        "reference": (
            "Algorithmic complexity measures an algorithm's resource requirements, such "
            "as its running time or memory use, as the input size grows."
        ),
    },
    {
        "source_index": 184,
        "instruction": (
            'Create a SQL query to retrieve all the products from the "Shirt" category.'
        ),
        "reference": "SELECT * FROM products WHERE category = 'Shirt';",
    },
    {
        "source_index": 197,
        "instruction": "Name five flavors of ice cream.",
        "reference": (
            "Vanilla, chocolate, strawberry, mint chocolate chip, and cookies and cream."
        ),
    },
    {
        "source_index": 337,
        "instruction": 'Create a sentence that uses the phrase "on the contrary".',
        "reference": (
            "On the contrary, I think that we need to take a different approach to the situation."
        ),
    },
    {
        "source_index": 359,
        "instruction": "List three Mediterranean countries",
        "reference": "Italy, Greece, and Turkey are three Mediterranean countries.",
    },
    {
        "source_index": 362,
        "instruction": (
            'Rewrite the following sentence in simple terms: "I manage my budget using a '
            'spreadsheet program."'
        ),
        "reference": "I keep track of my money using a spreadsheet.",
    },
    {
        "source_index": 384,
        "instruction": "Give an example of how gravity affects us in everyday life.",
        "reference": "Gravity keeps people and objects on the ground instead of floating away.",
    },
)
