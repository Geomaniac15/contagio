import random, string, os, sys, time, json, logging, requests, re

beta = 0.3
gamma = 0.1

def simulate_epidemic(population_size, initial_infected, days):
    susceptible = population_size - initial_infected
    infected = initial_infected
    recovered = 0

    results = []

    for day in range(days):
        new_infected = beta * susceptible * infected / population_size
        new_recovered = gamma * infected

        susceptible -= new_infected
        infected += new_infected - new_recovered
        recovered += new_recovered

        results.append({
            'day': day,
            'susceptible': susceptible,
            'infected': infected,
            'recovered': recovered
        })

    return results

def plot_results(results):
    import matplotlib.pyplot as plt

    days = [result['day'] for result in results]
    susceptible = [result['susceptible'] for result in results]
    infected = [result['infected'] for result in results]
    recovered = [result['recovered'] for result in results]

    plt.plot(days, susceptible, label='Susceptible')
    plt.plot(days, infected, label='Infected')
    plt.plot(days, recovered, label='Recovered')
    plt.xlabel('Days')
    plt.ylabel('Population')
    plt.title('Epidemic Simulation')
    plt.legend()
    plt.show()

def main():
    population_size = 1000
    initial_infected = 10
    days = 160

    results = simulate_epidemic(population_size, initial_infected, days)
    plot_results(results)

if __name__ == '__main__':
    main()
