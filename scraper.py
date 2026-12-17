#IMPORT LIBRARIES
from bs4 import BeautifulSoup
import requests
import time

#IMPORT CSV LIBRARY
import csv

# Name of the file the scraped rows are written to (analysis.py reads this file)
OUTPUT_FILE = 'all_hockey_teams.csv'

# 1. Open the file once outside the loop
with open(OUTPUT_FILE, 'w', newline='', encoding='utf-8') as file:
    writer = csv.writer(file)
    writer.writerow(['Team', 'Year', 'Wins', 'Losses', 'Win %','Goals For', 'Goals Against', '+/-'])

    # 2. Loop through pages 1 to 24
    for page_num in range(1, 25):
        print(f"--- SCRAPING PAGE {page_num} ---"+'\n')

        # We add the page_num to the URL
        url = f"https://www.scrapethissite.com/pages/forms/?page_num={page_num}"
        page_to_scrape = requests.get(url, timeout=30)
        # Stop with a clear error if the page did not load (instead of silently writing nothing)
        page_to_scrape.raise_for_status()
        soup = BeautifulSoup(page_to_scrape.text, 'html.parser')

        #FIND ALL THE ITEMS IN THE PAGE WITH A BASED ON THE CLASS ATTRIBUTE AND STORE THE LIST AS A VARIABLE
        teams = soup.findAll('td', attrs={'class':'name'})
        year = soup.findAll('td', attrs={"class":"year"})
        wins = soup.findAll('td', attrs={'class':'wins'})
        losses = soup.findAll('td', attrs={"class":"losses"})
        winPct = soup.findAll('td', attrs={'class':'pct'})
        Goalsf = soup.findAll('td', attrs={"class":"gf"})
        GoalsA = soup.findAll('td', attrs={'class':'ga'})
        plusMinus = soup.findAll('td', attrs={"class":"diff"})

        #LOOP THROUGH ALL THE LISTS USING THE 'ZIP' FUNCTION
        #AND PRINT AND FORMAT THE RESULTS

        for team, y, w, l, p, gf, ga, pm in zip(teams, year, wins, losses, winPct, Goalsf, GoalsA, plusMinus):
            clean_team = team.text.strip()
            clean_year = y.text.strip()
            clean_wins = w.text.strip()
            clean_losses = l.text.strip()
            clean_winPct = p.text.strip()
            clean_Goalsf = gf.text.strip()
            clean_GoalsA = ga.text.strip()
            clean_plusMinus = pm.text.strip()
            print("Team - " + clean_team + "\nYear - " + clean_year + "\nWins - " + clean_wins + "\nLosses - " + clean_losses + "\nWin % - " + clean_winPct + "\nGoals For - " + clean_Goalsf + "\nGoals Against - " + clean_GoalsA + "\nPlus/Minus - " + clean_plusMinus+"\n\n")
            #WRITE EACH ITEM AS A NEW ROW IN THE CSV
            writer.writerow([clean_team, clean_year, clean_wins, clean_losses, clean_winPct, clean_Goalsf, clean_GoalsA, clean_plusMinus])
        print(f"Successfully finished scraping page {page_num}!")
        print("-" * 30 + "\n")
        # Short pause between pages to be polite to the website
        time.sleep(0.5)
print(f"COMPLETED: All pages scraped. You can now open {OUTPUT_FILE}!")