
from getpass import getpass
from qiskit_ibm_runtime import QiskitRuntimeService

token = getpass("IBM Cloud API key: ").strip()
crn = input("IBM Quantum instance CRN: ").strip()

print("Connecting to IBM Quantum...")

service = QiskitRuntimeService(
    channel="ibm_quantum_platform",
    token=token,
    instance=crn
)

print("Authentication successful!")

backends = service.backends(
    min_num_qubits=25,
    operational=True,
    simulator=False
)

for backend in backends:
    print(
        backend.name,
        "Qubits:", backend.num_qubits
    )

QiskitRuntimeService.save_account(
    channel="ibm_quantum_platform",
    token=token,
    instance=crn,
    overwrite=True,
    set_as_default=True
)

print("Account saved successfully.")
