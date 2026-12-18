# Accès à distance : le VPN Passerelle

_Dernière mise à jour : 15/09/2025 — Propriétaire : DSI — Version 2_

Depuis **septembre 2025**, l'accès à distance passe par **Passerelle**, l'application VPN de Tessaline fondée sur WireGuard. Elle remplace le client OpenVPN, dont les profils `.ovpn` ne fonctionnent plus depuis le 30 septembre 2025.

## Installation

1. Ouvrir le portail **Libre-Service**, rubrique « Catalogue de logiciels ».
2. Installer **Passerelle** (aucune demande ni ticket n'est nécessaire).
3. Lancer Passerelle et se connecter avec son compte SSO ; la double authentification est demandée.

## Quand faut-il le VPN ?

Le VPN est **obligatoire** hors des locaux pour accéder à l'intranet, au Git interne, aux serveurs et aux partages réseau. Il **n'est pas nécessaire** pour la messagerie, l'agenda, Kiosque et Frais+, accessibles directement sur Internet avec la double authentification.

## Bon à savoir

- La connexion est coupée automatiquement au bout de **12 heures** ; il suffit de se reconnecter.
- Passerelle est autorisé depuis la France et les pays de l'Union européenne. Pour un déplacement hors de l'UE, prévenir le RSSI au moins **5 jours ouvrés** avant le départ.
- En cas de problème, voir la page « VPN : dépannage ».
