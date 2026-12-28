"""
asks.py - many different questions, for teach.py: what people ask a model on their own Mac. Code first, because that is what most words are written for:
new code, code that is changed, an agent with tools that reads and edits files; then explanations, letters, lists, data, small puzzles.

The code that is shown to the model is Python's own library, which is on every Mac that runs this.
"""
import glob, os, random, sysconfig

THINGS = """an LRU cache with get and put|a rate limiter with a token bucket|a function that parses ISO 8601 dates|a small event emitter|a priority queue on a binary heap|a trie with autocomplete|a command line tool that finds duplicate files
a function that merges overlapping intervals|a retry helper with exponential backoff and jitter|a CSV reader that yields typed rows|a thread pool that returns results in order|a simple template engine with loops|a function that diffs two nested objects
a markdown to HTML converter for headings, lists and links|a debounce and a throttle function|a binary search that finds the first match|a topological sort with cycle detection|a tiny HTTP server with two routes|a client for a JSON API with pagination
a password generator with rules|a function that formats bytes for people|a matrix class with multiplication|a tokenizer for arithmetic expressions|a recursive descent parser for expressions|a state machine for an order|a bank account with a transaction log
a function that validates email addresses and explains what is wrong|a log parser that counts errors by hour|a file watcher that runs a command|a config loader that merges defaults, a file and the environment|a bloom filter|a ring buffer
a sudoku solver|a game of life on a grid|a tic tac toe player that never loses|a word counter that ignores case and punctuation|a dependency injection container|an undo and redo stack|a job queue with priorities and retries|a memoize decorator with a time limit
a web scraper that respects robots.txt|a script that resizes all images in a folder|a function that groups records by several keys|a pagination helper|a URL shortener with an in-memory store|a chat room over websockets|a login form with validation
a table that can be sorted and filtered|a countdown timer|a dark mode switch that remembers the choice|a progress bar|a carousel|a to-do list with drag and drop|a shopping cart|a weather widget that calls an API|a modal dialog that can be used with the keyboard
unit tests for a function that splits a bill|an iterator over the lines of a huge file in reverse|a function that converts between Roman and Arabic numbers|a consistent hash ring|a simple neural network with one hidden layer|k-means clustering|a linear regression by hand""".replace("\n", "|").split("|")
IN = ["Python"] * 6 + ["TypeScript"] * 4 + ["JavaScript"] * 2 + ["Go", "Go", "Rust", "Rust", "Swift", "Swift", "Java", "C", "C++", "Bash", "Ruby", "Kotlin", "React with TypeScript", "React with TypeScript"]
HOW = ["", "", "", "With short comments.", "Keep it under 40 lines.", "Only the code, no explanation.", "Explain the main idea first, then the code.", "Include a short example of how it is used.", "Add tests.", "Handle errors properly.", "Make it as fast as you can and say why it is fast.", "No external libraries."]
ABOUT = """how a hash map works|the difference between TCP and UDP|what a compiler does|how garbage collection works|why the sky is blue|how a transformer model writes text|what quantization does to a language model|how public key encryption works|what a database index is|how Git stores its history
what happens when I type an address into a browser|the CAP theorem|how interest rates affect house prices|how vaccines work|why airplanes fly|how a heat pump works|what inflation is|how DNS works|the difference between a process and a thread|what eventual consistency means|how a CPU cache works
what a B-tree is good for|how OAuth works|what makes a good unit test|how speculative decoding makes language models faster|the difference between supervised and unsupervised learning|how a jet engine works|what a mutex is|how streaming services recommend shows|what CPM means in advertising
how connected TV advertising is sold|what EBITDA is|how a term sheet works|the difference between revenue and bookings|what churn is and how to measure it|how black holes form|why leaves change color|how sourdough rises|how batteries age|how GPS finds a position|what a neural engine in a chip does
how memory bandwidth limits a GPU|what lazy loading is|how to read a flame graph|what idempotent means in an API|when to use a queue between services|how a B2B sales funnel works|the history of the bicycle|how the immune system remembers|what dark matter might be|how tides work""".replace("\n", "|").split("|")
FOR = ["", "", "in three sentences", "to a ten year old", "to a new engineer", "with an example", "as a list of steps", "with a comparison to everyday life", "in detail", "and name one common mistake", "to someone who runs a business"]
WRITE = """an email to a customer whose order is late|an email that declines a meeting politely|a message to a team about a delayed launch|a job description for a data engineer|a short product announcement|release notes for a small update|a cover letter for a product manager|an agenda for a one hour planning meeting
the opening of a short story about a lighthouse keeper|a scene in which two old friends meet at an airport|a fairy tale about a robot who learns to cook|a speech for a retirement party|a thank you note to a mentor|a post about what I learned from a failed project|a summary of a quarterly result with three risks
a plan for a weekend in Lisbon|a training plan for a first 10 km run|a shopping list and recipes for five quick dinners|a packing list for a week of hiking|a review of a coffee machine|an FAQ for a parking app|a privacy notice in plain words|a pitch for a TV network in gyms and bars, one paragraph
feedback for a colleague whose reports are too long|a decision memo about building or buying a tool|a list of twenty names for a hiking app|a bug report for a crash on startup|a README for a command line tool|a one page brief for a designer|interview questions for a head of sales""".replace("\n", "|").split("|")
DATA = """Write a SQL query that finds the ten customers with the highest revenue in the last 90 days, with tables customers(id, name) and orders(id, customer_id, total, created_at).|Write a SQL query that shows month over month growth of signups.|Make a JSON object that describes three books with title, author, year and tags.
Write a regular expression for US phone numbers and explain every part.|Write a bash script that backs up a folder with the date in the name and keeps the last seven backups.|Write a Dockerfile for a small Python web app.|Write a GitHub Actions workflow that runs tests on every push.|Write a Makefile for a C project with two source files.
Turn this into a table: apples 3 at 1.20, pears 5 at 0.80, plums 12 at 0.30. Add totals.|List the planets with their distance from the sun, diameter and number of moons as a table.|Write a YAML file that configures three services, their ports and their environment.|Write a CSS grid layout with a header, a sidebar and a footer.
A shop sells pens at 1.20 and notebooks at 3.50. I buy 7 pens and 4 notebooks and pay with 50. What do I get back? Show every step.|A train leaves at 9:40 and arrives at 13:05 with a stop of 12 minutes. How long did it drive?|I invest 5,000 at 4 percent a year. What do I have after 10 years, and how long until it doubles?
Three friends split a bill of 87.60 with a tip of 18 percent. One had only a drink for 4.50. How would you split it?|Which is larger, 3/7 or 5/12? Show how you know.|Is 2,027 a prime number? Show the steps.|Write a crontab line for every weekday at 7:30 and explain it.|Write a git command that undoes the last commit but keeps the changes, and explain when not to use it.
Convert this curl command to Python with requests: curl -X POST https://api.example.com/v1/items -H 'Authorization: Bearer TOKEN' -H 'Content-Type: application/json' -d '{"name": "lamp", "price": 12.5}'|Write the types for a REST API of a library in TypeScript: books, members, loans.""".replace("\n", "|").split("|")
CHANGE = ["Add type hints everywhere and return the whole code.", "Add a docstring to every function. Return the whole code.", "Find bugs or risky places in this code. Be specific.", "Explain what this code does, step by step.", "Rewrite this in TypeScript.", "Write unit tests for this with pytest.",
          "Make this easier to read without changing what it does. Return the whole code.", "Which edge cases are not handled here? Then fix the most important one.", "Summarize this in five bullet points.", "Rename the variables so that the code explains itself. Return the whole code.",
          "Add logging in the right places. Return the whole code.", "Could this be faster? Show the change as a diff.", "Write a code review for this, as you would for a colleague.", "Turn the main function into a class. Return the whole code."]
JOBS = ["Add a parameter `verbose` to the main function in {f} that prints what happens.", "The function `{n}` in {f} should also accept None and then return an empty result. Please change it.", "Rename `{n}` in {f} to something clearer, everywhere in the file.", "Add a docstring to `{n}` in {f}.",
        "There is a bug report that `{n}` in {f} is slow for large inputs. Take a look and improve it.", "Add error handling to `{n}` in {f}.", "Write a test for `{n}` in {f} and put it into tests/.", "What does `{n}` in {f} do? Do not change anything."]
SYSTEM = """You are a coding agent that works in the user's project through tools. Read a file before you edit it. Make the smallest change that solves the task, follow the style of the project, and keep answers short. When you are done, say in one or two sentences what you changed."""


def tool(name, what, **p):
    return dict(type="function", function=dict(name=name, description=what, parameters=dict(type="object", properties={k: dict(type="string", description=v) for k, v in p.items()}, required=list(p))))


TOOLS = [tool("read", "Reads a file of the project", filePath="The path of the file"), tool("edit", "Replaces text in a file. oldString must appear exactly once", filePath="The path of the file", oldString="The text to replace", newString="The text to put there"),
         tool("write", "Writes a new file", filePath="The path of the file", content="The whole content"), tool("bash", "Runs a command in the project", command="The command", description="What it does, in a few words"),
         tool("grep", "Searches the project", pattern="A regular expression", path="Where to search")]


def pieces(rng, least=25, most=90):
    """functions and classes of Python's library: (file, name, text)"""
    import ast
    root = sysconfig.get_paths()["stdlib"]
    files = sorted(f for f in glob.glob(os.path.join(root, "*.py")) + glob.glob(os.path.join(root, "*", "*.py")) if not any(x in f for x in ("site-packages", "test", "idlelib", "lib2to3", "encodings", "turtledemo")))
    rng.shuffle(files)
    while True:
        for f in files:
            try:
                text = open(f, encoding="utf-8").read()
                parts = [n for n in ast.parse(text).body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and least <= n.end_lineno - n.lineno <= most]
            except (OSError, SyntaxError, ValueError):
                continue
            if parts:
                n = rng.choice(parts)
                yield os.path.relpath(f, root), n.name, "\n".join(text.split("\n")[n.lineno - 1:n.end_lineno])


def asks(seed=1):
    """without end: dict(kind, messages, tools)"""
    rng = random.Random(seed)
    code = pieces(rng)
    user = lambda t: dict(kind=kind, messages=[dict(role="user", content=t)], tools=None)
    while True:
        kind = rng.choices(["new", "change", "agent", "explain", "write", "data", "more"], [26, 22, 22, 10, 9, 6, 5])[0]
        if kind == "new":
            yield user(f"{rng.choice(['Write', 'Write', 'Create', 'Implement', 'I need', 'Can you write'])} {rng.choice(THINGS)} in {rng.choice(IN)}. {rng.choice(HOW)}".strip())
        elif kind == "change":
            _, _, text = next(code)
            yield user(f"{rng.choice(CHANGE)}\n\n```python\n{text}\n```" if rng.random() < 0.6 else f"```python\n{text}\n```\n\n{rng.choice(CHANGE)}")
        elif kind == "agent":
            f, n, text = next(code)
            f = "src/" + f
            talk = [dict(role="system", content=SYSTEM), dict(role="user", content=rng.choice(JOBS).format(f=f, n=n))]
            if rng.random() < 0.85:                                      # it has read the file already
                lines = "\n".join(f"{i + 1:5}\t{x}" for i, x in enumerate(text.split("\n"))) if rng.random() < 0.5 else text
                talk += [dict(role="assistant", content="", tool_calls=[dict(type="function", id="call_1", function=dict(name="read", arguments=dict(filePath=f)))]), dict(role="tool", tool_call_id="call_1", name="read", content=lines)]
            yield dict(kind=kind, messages=talk, tools=TOOLS)
        elif kind == "explain":
            yield user(f"{rng.choice(['Explain', 'Explain', 'Describe', 'Tell me'])} {rng.choice(ABOUT)} {rng.choice(FOR)}".strip() + ".")
        elif kind == "write":
            yield user(f"Write {rng.choice(WRITE)}. {rng.choice(['', 'Keep it short.', 'Friendly, not too formal.', 'About 200 words.', 'Use headings.'])}".strip())
        elif kind == "data":
            yield user(rng.choice(DATA))
        else:                                                            # a talk that goes on
            a, b = rng.choice(ABOUT), rng.choice(["Give me an example.", "Can you show that in code?", "Make it shorter.", "What would an expert add?", "And what are the downsides?", "Turn that into a table."])
            yield dict(kind=kind, messages=[dict(role="user", content=f"Explain {a} in three sentences."), dict(role="assistant", content=f"In short, {a} comes down to a few simple ideas that work together. The details depend on the case, but the principle is always the same."), dict(role="user", content=b)], tools=None)
