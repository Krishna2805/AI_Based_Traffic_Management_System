
#----------------------------------------------------------------------------
import main
import tkinter as tk

if not main.total_priorities_per_image:
    print("No images were processed, so there are no green times to show.")
    raise SystemExit

root = tk.Tk()
root.title("Green Signal Times for Each Lane")
root.geometry("500x500")    

def calculate_green_time(priority):
    if priority == 0:
        return 10  # Minimum time if no vehicles
    elif priority < 10:
        return 15  # 15 seconds if low priority
    elif priority < 20:
        return 20  # 20 seconds if medium priority
    elif priority < 30: 
        return 25  # 25 seconds if high priority
    else:
        return 30  # 30 seconds if very high priority

for lane, priority in main.total_priorities_per_image.items():
    green_time = calculate_green_time(priority)  
    text = f"Lane {lane}\nPriority: {priority}\n Green Time: {green_time} seconds"
    
   
    lane_frame = tk.Frame(root, bg="lightgray", width=200, height=100, relief="groove", bd=2)
    lane_frame.grid(row=(lane - 1) // 2, column=(lane - 1) % 2, padx=10, pady=10, sticky="nsew")
    
    label = tk.Label(lane_frame, text=text, bg="lightgray", font=("Arial", 12), justify="center")
    label.pack(expand=True, fill="both")

root.grid_rowconfigure(0, weight=1)
root.grid_rowconfigure(1, weight=1)
root.grid_columnconfigure(0, weight=1)
root.grid_columnconfigure(1, weight=1)

# Close after main.DISPLAY_SECONDS, or earlier when 'q' is pressed
print(f"Signal window closes in {main.DISPLAY_SECONDS} s; press q in it to close it now.")
root.bind("<KeyPress-q>", lambda event: root.destroy())
root.after(int(main.DISPLAY_SECONDS * 1000), root.destroy)
root.focus_force()

root.mainloop()

