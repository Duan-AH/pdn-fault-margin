"""AES u023, 20-cycle window starting at 1184. Voltages are drops from VDD.

Ports 0 and 1 retain the M1 pin at (301555,478975) and the chip-peak pin
at (278916,400173), the same maximizer in all five full-network solves.
Ports 2 and 3 bound the open M5-M6 via at (304140,416400). Ports 4-9
represent two M4 boundaries, three M3 contacts and the original M5 tap.
The edit adds port 10, the M5 tap at (308940,476400). Coordinates are DBU.
"""
import csv
import sys

import numpy as np

# Kron reduction of the exterior grid with 14,269 pin currents. For retained
# ports p and interior i: Y = Gpp - Gpi Gii^-1 Gip, LOAD = Ip - Gpi Gii^-1 Ii.
# LOAD is in A, GROUND is the row sum of Y in S. All edge arrays store
# conductances in S in strict upper-triangle order, one row at a time.
LOAD = [
    1.196664050094e-05, 0.0001883880049269, 0.0009208655051104, 0, 0.0003235314191713, 0,
    7.06047312291e-05, 5.437443025757e-05, 6.899705699899e-06, 0,
]
GROUND = [
    0.01283197883885, 0.02958941505826, 0.1578037131956, 1.333333333333, 0.05971754516072, 0,
    0.01853171833864, 0.01622184036934, 0.003975875592865, 0.952380952381,
]
EXTERIOR = [
    8.952132805223e-06, 0.0001412081086994, 0, 0.0002561864335991, 0, 0.0001319749641732,
    0.0001205687714613, 0.1598535395426, 0,
    0.02379474037176, 0, 0.0007676795788347, 0, 3.347691036891e-05, 1.597593124576e-05,
    1.808309538354e-06, 0,
    0, 0.07147191410883, 0, 0.0005386654142264, 0.0002839248241184, 4.599124141111e-05, 0,
    0, 0, 0, 0, 0, 0,
    0, 0.0009768905680653, 0.000512394156651, 8.191911777813e-05, 0,
    0, 0, 0, 0,
    0.0002492866246923, 3.413703563811e-05, 0,
    4.488487269547e-05, 0,
    0,
]
M4 = [
    0.06432976894119, 0.3504288561993, 0.107543580858, 0.001436440752724, 0.1567043396506,
    0.02367285551131, 0.08844142059611, 0.557289829559, 1.216232296143,
    0.03957520278269, 0.0005285990444144, 0.05766598033225,
    0.001974837821799, 0.2154392070789,
    0.02715765443768,
]
M4_ECO = [
    0.06173567367676, 0.3480325476841, 0.09860355932578, 0.001378498032104, 0.1202911335023,
    0.05690086634429,
    0.02271794676351, 0.08487367419062, 0.5501853527, 1.051095665717, 0.4971987257086,
    0.03628486281164, 0.000507269833148, 0.04426561571744, 0.02093879905345,
    0.001895147259021, 0.1653752205775, 0.07822682352694,
    0.02346995228239, 0.0111019678748,
    0.6210598181171,
]


def laplacian(n, edges):
    adjacency = np.zeros((n, n))
    adjacency[np.triu_indices(n, 1)] = edges
    adjacency += adjacency.T
    return np.diag(adjacency.sum(axis=1)) - adjacency


def drops(series_ohm=None):
    """None denotes the original grid. An open stack retains the added M4."""
    grid = np.diag(GROUND) + laplacian(10, EXTERIOR)
    current = np.array(LOAD)
    if series_ohm is None:
        grid[4:, 4:] += laplacian(6, M4)
    else:
        grid = np.pad(grid, (0, 1))
        current = np.append(current, 0.)
        grid[4:, 4:] += laplacian(7, M4_ECO)
        grid[-1, -1] += 1. / series_ohm
    return np.linalg.solve(grid, current)[:2] * 1e6


if __name__ == "__main__":
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["series_ohm", "pin_change_uV", "chip_peak_change_uV"])
    before = drops()
    for resistance in (1.05, 6, 105, np.inf):
        pin, peak = drops(resistance) - before
        out.writerow([resistance, f"{pin:.6f}", f"{peak:.6f}"])
