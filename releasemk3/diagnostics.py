import numpy as np

class HipDiagnostics:

    def ce_angle(self, center, lateral):
        v = lateral - center
        vertical = np.array([0, 1])
        return np.degrees(np.arccos(np.clip(np.dot(v, vertical)/(np.linalg.norm(v)+1e-8),-1,1)))

    def ac_angle(self, lateral, medial):
        line = lateral - medial
        horizontal = np.array([1, 0])
        return np.degrees(np.arccos(np.clip(abs(np.dot(line, horizontal))/(np.linalg.norm(line)+1e-8),-1,1)))

    def coverage(self, center, lateral, medial):
        width = np.linalg.norm(lateral-medial)
        covered = np.linalg.norm(center-medial)
        return (covered/(width+1e-8))*100

    def analyze(self, kps):
        results = {}
        if len(kps)>=4:
            c, lat, med = kps[0], kps[1], kps[2]
            results['left'] = {
                "ce": self.ce_angle(c, lat),
                "ac": self.ac_angle(lat, med),
                "coverage": self.coverage(c, lat, med)
            }
        if len(kps)>=8:
            c, lat, med = kps[4], kps[5], kps[6]
            results['right'] = {
                "ce": self.ce_angle(c, lat),
                "ac": self.ac_angle(lat, med),
                "coverage": self.coverage(c, lat, med)
            }
        return results