import numpy as np
import src.graph_code_decoding.stabiliser_code as sc
from ldpc import BpDecoder, BpOsdDecoder
from galois import GF2
import networkx as nx
import galois
from src.graph_code_decoding.stabiliser_code import create_graph_code
from src.graph_code_decoding.tableau import tableau2paulistring


def pass_to_decoder(T,X_logicals,lost_qubits:list,CSS:bool,logical_qubits:list=[0],rounds:int=1,max_iter:int=100):
    #assumes T is already in its reduced form! Full rank!
    # works perfectly for CSS codes
    # TODO: works for non-CSS, but does a different optimisation


    #finds a short X operator
    if sc.rank_F2(T)<T.shape[0]:

        raise ValueError('T not full rank')

    n_qubits=T.shape[1]//2 #integer division

    num_gen=T.shape[0]

    num_gen_x=num_gen//2

    if not isinstance(T, galois.FieldArray):
        T=GF2(T)
    #X_logicals,Z_logicals,logicals=find_logical_op_basis(T,n_qubits)

    #if X_logicals==None or Z_logicals==None:
        #raise TypeError('X_logicals or Z_logicals are None. Means that T somewhere turned into a non-CSS code.')

    if isinstance(X_logicals,list):
        X_logicals=sc.tableau_list_to_matrix(X_logicals)

    if CSS:
        T=T[:num_gen_x,:n_qubits]
        num_gen=num_gen_x


    H=sc.append_rows_to_tableau(T,X_logicals)

    H,destroyed_logicals=sc.remove_lost_qubits_from_tableau(H,lost_qubits,row_in_T_where_logical_begins=num_gen,CSS=CSS)

    if destroyed_logicals:
        print('Logical information lost')
        return None

    H=sc.kick_out_qubits(H,lost_qubits)
    num_gen =H.shape[0]-(len(X_logicals)-len(destroyed_logicals)) #number of generators has reduced
    syndrome = np.zeros(H.shape[0], dtype=int)
    for k in logical_qubits:
        syndrome[num_gen + k] = 1  # 1 at the logical qubit's row, after the stabilizer rows

    syndrome_1d = syndrome.flatten()

    syndrome_1d = syndrome_1d.astype(np.uint8)


    if CSS:
        decoder = BpDecoder(H, max_iter=max_iter)
        result = decoder.decode(syndrome_1d)

    else:
        Omega=sc.construct_Omega_Matrix(n_qubits)
        Omega = GF2(Omega.astype(np.int64))
        H_eff= H @ Omega

        channel_probs = np.full(2 * n_qubits, 0.1)

        best = None
        best_weight = np.inf


        for _ in range(rounds):

            decoder = BpOsdDecoder(H_eff, channel_probs=channel_probs,
                                max_iter=max_iter, bp_method="ms",
                                osd_method="osd_cs", osd_order=6)
            result = decoder.decode(syndrome_1d)

            assert np.array_equal((H_eff @ GF2(result)), syndrome_1d), "decoded result does not reproduce the syndrome"
            assert result.any(), "decoder returned all-zero (no operator found)"

            pauli_weight=sc.compute_Pauli_weight(result)

            if pauli_weight < best_weight:
                best_weight = pauli_weight
                best = result.copy()

            y_mask = sc.y_positions(result)
            channel_probs[:n_qubits][y_mask] = np.minimum(channel_probs[:n_qubits][y_mask] * 2, 0.49) #doubling the old probability
            channel_probs[n_qubits:][y_mask] = np.minimum(channel_probs[n_qubits:][y_mask] * 2, 0.49)

        result=best

    return result


def main():

    numq = 16
    g = nx.erdos_renyi_graph(numq, 0.7)
    #g = nx.cycle_graph(numq)
    g = nx.to_numpy_array(g, dtype = np.uint16)

    xlogi, zlogi, stabi = create_graph_code(g)
    #for i in range(stabi.shape[0]):
        #print(tableau2paulistring(stabi[i,:]))

    T=sc.tableau_list_to_matrix(stabi)
    #X_logicals,Z_logicals,logicals=find_logical_op_basis(T,n_qubits)
    lost_qubits=[0,1]
    short_x=pass_to_decoder(T,xlogi,lost_qubits,False,rounds=18,max_iter=100)
    print('xlogical: ',tableau2paulistring(short_x))
    print('zlogical: ',tableau2paulistring(zlogi))
    return short_x




if __name__ == "__main__":

    main()



