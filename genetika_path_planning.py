import numpy as np
import datetime

# ============================================================
# KONFIGURASI GRID & PARAMETER
# ============================================================
GRID_ROWS    = 8
GRID_COLS    = 8
START        = (0, 0)
GOAL         = (7, 7)
OBSTACLES    = [(1,1),(1,2),(2,2),(3,2),(3,3),(4,4),(5,4),(5,5),(6,5)]

MAX_POPULATION = 30
MUTATION_RATE  = 0.15
MAX_STEPS      = 20          # panjang kromosom (jumlah langkah)
MOVES = {'U':(-1,0), 'D':(1,0), 'L':(0,-1), 'R':(0,1)}

startTime = datetime.datetime.now()

# ============================================================
# FUNGSI BANTU GRID
# ============================================================
def is_valid(pos):
    r, c = pos
    return 0 <= r < GRID_ROWS and 0 <= c < GRID_COLS and pos not in OBSTACLES

def simulate_path(chromosome):
    """Jalankan kromosom langkah-demi-langkah, kembalikan posisi akhir."""
    pos = START
    path = [pos]
    for gene in chromosome:
        dr, dc = MOVES[gene]
        new_pos = (pos[0]+dr, pos[1]+dc)
        if is_valid(new_pos):
            pos = new_pos
        path.append(pos)
    return pos, path

# ============================================================
# KOMPONEN ALGORITMA GENETIKA
# ============================================================
def create_chromosome():
    """Buat kromosom acak (rangkaian langkah)."""
    return ''.join(np.random.choice(list(MOVES.keys()), size=MAX_STEPS))

def calculate_fitness(chromosome):
    """
    Fitness = 1 / (jarak_manhattan + 1)
    Semakin dekat ke GOAL → fitness semakin tinggi.
    Bonus besar jika tepat mencapai GOAL.
    """
    final_pos, _ = simulate_path(chromosome)
    dist = abs(final_pos[0] - GOAL[0]) + abs(final_pos[1] - GOAL[1])
    if final_pos == GOAL:
        return 1000.0          # bonus mencapai tujuan
    return 1.0 / (dist + 1)

def create_population():
    population = {}
    while len(population) < MAX_POPULATION:
        chrom = create_chromosome()
        population[chrom] = calculate_fitness(chrom)
    return population

def selection(population):
    """Pilih 2 kromosom terbaik sebagai parent."""
    pop = dict(population)
    parent = {}
    for _ in range(2):
        best = max(pop, key=pop.get)
        parent[best] = pop[best]
        del pop[best]
    return parent

def crossover(parent):
    """Single-point crossover di tengah kromosom."""
    child = {}
    cp = MAX_STEPS // 2
    p1, p2 = list(parent.keys())
    for i in range(2):
        new_chrom = [p1, p2][i][:cp] + [p2, p1][i][cp:]
        child[new_chrom] = calculate_fitness(new_chrom)
    return child

def mutation(child):
    """Ubah gen secara acak sesuai mutation_rate."""
    mutant = {}
    for chrom in child:
        data = list(chrom)
        for j in range(len(data)):
            if np.random.rand() <= MUTATION_RATE:
                data[j] = np.random.choice(list(MOVES.keys()))
        new_chrom = ''.join(data)
        mutant[new_chrom] = calculate_fitness(new_chrom)
    return mutant

def regeneration(mutant, population):
    """Ganti kromosom terburuk dengan mutan baru."""
    for _ in range(len(mutant)):
        worst = min(population, key=population.get)
        del population[worst]
    population.update(mutant)
    return population

def best_chromosome(pop):
    return max(pop, key=pop.get)

def best_fitness(pop):
    return pop[best_chromosome(pop)]

# ============================================================
# VISUALISASI GRID
# ============================================================
def draw_grid(path):
    grid = [['.' for _ in range(GRID_COLS)] for _ in range(GRID_ROWS)]
    for (r,c) in OBSTACLES:
        grid[r][c] = '#'
    for (r,c) in path:
        if grid[r][c] == '.':
            grid[r][c] = '*'
    sr, sc = START
    gr, gc = GOAL
    grid[sr][sc] = 'S'
    grid[gr][gc] = 'G'
    print("\n  " + " ".join(str(i) for i in range(GRID_COLS)))
    for i, row in enumerate(grid):
        print(f"{i} " + " ".join(row))
    print()

# ============================================================
# PROGRAM UTAMA
# ============================================================
print("=" * 55)
print("  SIMULASI PERENCANAAN GERAK - ALGORITMA GENETIKA")
print("=" * 55)
print(f"  Grid       : {GRID_ROWS}x{GRID_COLS}")
print(f"  Start      : {START}  |  Goal : {GOAL}")
print(f"  Populasi   : {MAX_POPULATION}")
print(f"  Mutation   : {MUTATION_RATE}")
print(f"  Max Langkah: {MAX_STEPS}")
print("=" * 55)
print(f"{'Generasi':<10}{'Fitness':<12}{'Posisi Akhir':<16}{'Waktu'}")
print("-" * 55)

generation   = 0
reached_goal = False

population = create_population()
parent     = selection(population)

while True:
    generation += 1
    chrom      = best_chromosome(parent)
    fitness    = best_fitness(parent)
    final_pos, path = simulate_path(chrom)
    timeDiff   = datetime.datetime.now() - startTime

    print(f"{generation:<10}{round(fitness,4):<12}{str(final_pos):<16}{timeDiff}")

    if final_pos == GOAL:
        reached_goal = True
        break
    if generation >= 500:          # batas generasi
        break

    child      = crossover(parent)
    mutant     = mutation(child)
    population = regeneration(mutant, population)
    parent     = selection(population)

# ============================================================
# HASIL AKHIR
# ============================================================
print("=" * 55)
if reached_goal:
    print(f"  ✓ GOAL TERCAPAI pada generasi ke-{generation}!")
else:
    print(f"  ✗ Batas generasi tercapai. Posisi terbaik: {final_pos}")

print(f"  Kromosom terbaik : {chrom}")
print(f"  Panjang jalur    : {len(path)} langkah")
print("=" * 55)
print("\n  VISUALISASI JALUR TERBAIK ('*' = jalur, '#' = rintangan):")
draw_grid(path)