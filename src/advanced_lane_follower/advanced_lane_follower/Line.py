import numpy as np

# Define a class to receive the characteristics of each line detection
class Line():
    def __init__(self):
        # was the line detected in the last iteration?
        self.detected = False  
        # x values of the last n fits of the line
        self.recent_xfitted = [] 
        #average x values of the fitted line over the last n iterations
        self.bestx = None     
        #polynomial coefficients averaged over the last n iterations
        self.best_fit = None  
        #polynomial coefficients for the most recent fit
        self.current_fit = [np.array([False])]  
        #radius of curvature of the line in some units
        self.radius_of_curvature = None 
        #distance in meters of vehicle center from the line
        self.line_base_pos = None 
        #difference in fit coefficients between last and new fits
        self.diffs = np.array([0,0,0], dtype='float') 
        #x values for detected line pixels
        self.allx = None  
        #y values for detected line pixels
        self.ally = None

    def add_fit(self, ally, allx):
        self.allx, self.ally = allx, ally

        # Sanity check
        if len(allx) > 0:
            self.detected = True
            self.current_fit = np.polyfit(ally, allx, 2)

            # Smooth the fit over the last N frames (e.g., 5 frames)
            if self.best_fit is None:
                self.best_fit = self.current_fit
            else:
                self.best_fit = 0.9 * self.best_fit + 0.1 * self.current_fit

            self.radius_of_curvature = self.get_curvature(self.best_fit)
            self.line_base_pos = self.get_line_pos(self.best_fit)
        else:
            self.detected = False

    def get_curvature(self, fit):
        ym_per_pix = 30/720 # meters per pixel in y dimension
        xm_per_pix = 3.7/700 # meters per pixel in x dimension
        y_eval = 720 # y-value where we want radius of curvature

        fit_cr = np.polyfit(self.ally*ym_per_pix, self.allx*xm_per_pix, 2)
        curverad = ((1 + (2*fit_cr[0]*y_eval*ym_per_pix + fit_cr[1])**2)**1.5) / np.absolute(2*fit_cr[0])
        return curverad

    def get_line_pos(self, fit):
        xm_per_pix = 3.7/700 # meters per pixel in x dimension
        y_eval = 720 # y-value where we want line position

        line_pos_pixels = fit[0]*(y_eval**2) + fit[1]*y_eval + fit[2]
        return line_pos_pixels * xm_per_pix
