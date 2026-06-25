import matplotlib.pyplot as plt
import seaborn as sns

print("Generating Figure 4.6: TAM Usability Chart...")

# 1. The survey data from your 10 participants
metrics = ['Perceived Usefulness (PU)', 'Perceived Ease of Use (PEOU)']
scores = [4.52, 4.40]

# 2. Set up the high-resolution canvas
plt.figure(figsize=(8, 6), dpi=300)
sns.set_theme(style="whitegrid")

# 3. Draw the bar chart with custom enterprise colors
colors = ['#0055ff', '#2ca02c'] # Blue and Green
bars = plt.bar(metrics, scores, color=colors, width=0.5)

# 4. Add the exact score text inside the bars for readability
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval - 0.4, 
             f'{yval:.2f} / 5.00', 
             ha='center', va='bottom', color='white', fontweight='bold', fontsize=16)

# 5. Add academic styling and strict y-axis limits (0 to 5)
plt.ylim(0, 5.0)
plt.ylabel('Mean Likert Score (Maximum 5.0)', fontsize=12, fontweight='bold')
plt.title('Figure 4.6: Technology Acceptance Model (TAM) Evaluation', fontsize=14, fontweight='bold', pad=15)

# 6. Save the final image
plt.savefig('Figure_4_6_TAM_Results.png', bbox_inches='tight')
print("Success! 'Figure_4_6_TAM_Results.png' has been saved.")